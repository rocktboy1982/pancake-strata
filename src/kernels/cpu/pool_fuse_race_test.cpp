// STRATA_POOL_FUSE_PHASES (MOD_PLAN.md section 6, TEST_LEDGER.md T-1195): stress test of the fused gate/up + down phase.
// Unlike pool_tasks_test (every expert is the same blob with the same inputs, so a read of another expert's or an earlier
// layer's data cannot show), every expert here has its own weights and every token its own activation, and many back-to-back
// "layers" (calls with a different expert count / token mix / activation set, as decode windows are) are compared bit for bit
// against a serial per-expert reference computed here with the same kernels (as ExpertPool::drain calls them).
// Three formats: Q4_0 / Q4_0 (generic native kernels), Q2_0 / Q2_0 (the Q2_0 kernels, ActQ inputs), IQ2_XS / Q2_0 (the daily
// mix: native i-quant gate/up, Q2_0 down).  Run with STRATA_POOL_FUSE_PHASES=1 (ctest pool_fuse_race_test_fused) and without it
// (the default pool; must pass too).  Usage: pool_fuse_race_test [iterations] [seed]
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace cpu = strata::kernels::cpu;

namespace {
struct Pass { int gu, d; };

bool quantize(int type, const float* w, uint8_t* dst, int64_t rows, int64_t n) {
    std::vector<float> im;
    const float* imp = nullptr;
    if (ggml_quantize_requires_imatrix((ggml_type) type)) { im.assign((size_t) n, 1.0f); imp = im.data(); }
    ggml_quantize_init((ggml_type) type);
    return ggml_quantize_chunk((ggml_type) type, w, dst, 0, rows, n, imp) > 0;
}

int run_pass(const Pass& ps, int iters, unsigned seed) {
    const bool gu_q2 = cpu::q2_native_kernels(ps.gu), d_q2 = cpu::q2_native_kernels(ps.d);
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(ps.gu, ps.d, cpu::H, cpu::FF, f, err)) {
        std::printf("pass gu=%d down=%d: format unavailable here (%s), skipped\n", ps.gu, ps.d, err.c_str());
        return 0;
    }
    std::printf("pass gu=%d down=%d (gu on Q2_0 kernels %d, down %d)\n", ps.gu, ps.d, (int) gu_q2, (int) d_q2);
    constexpr int NE = 24;   // distinct experts (weights differ)
    std::mt19937 rng(seed);
    std::vector<std::vector<uint8_t>> blobs(NE, std::vector<uint8_t>(f.bytes));
    {
        std::vector<float> w((size_t) cpu::H * cpu::FF);
        std::uniform_real_distribution<float> u(-0.05f, 0.05f);
        for (int e = 0; e < NE; ++e) {
            bool ok = true;
            for (float& v : w) v = u(rng);
            ok &= quantize(ps.gu, w.data(), blobs[e].data(), cpu::FF, cpu::H);
            for (float& v : w) v = u(rng);
            ok &= quantize(ps.gu, w.data(), blobs[e].data() + f.up_off, cpu::FF, cpu::H);
            for (float& v : w) v = u(rng);
            ok &= quantize(ps.d, w.data(), blobs[e].data() + f.down_off, cpu::H, cpu::FF);
            if (!ok) { std::fprintf(stderr, "quantize failed (gu=%d down=%d)\n", ps.gu, ps.d); return 1; }
        }
    }
    // per layer-variant activations: NE experts x MAXT tokens, each its own vector
    const int NV = 6;
    const size_t NA = (size_t) NV * NE * cpu::MAXT;
    std::vector<std::vector<uint8_t>> act(NA, std::vector<uint8_t>(cpu::kNativeActBytes));
    std::vector<cpu::ActQ> qact(NA);
    {
        std::vector<float> x(cpu::H);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (size_t i = 0; i < NA; ++i) {
            for (float& v : x) v = nd(rng);
            if (gu_q2) cpu::act_quant_any(x.data(), cpu::H, qact[i]);
            else cpu::native_quant_act(f, x.data(), act[i].data());
        }
    }
    // serial reference for (variant v, expert e, token t), as ExpertPool::drain's branches
    // a token's rows round differently alone than in a group of 2 or more on some formats (native_gu_mt_min), so the reference
    // is computed for the job's own token count: kNts
    static const int kNts[4] = {1, 2, 4, cpu::MAXT};
    std::vector<float> ref[4];
    for (auto& r : ref) r.assign(NA * cpu::H, 0.f);
    {
        static float gb[cpu::MAXT][cpu::FF], ub[cpu::MAXT][cpu::FF], fb[cpu::MAXT][cpu::FF];
        static cpu::ActQ a2[cpu::MAXT];
        std::vector<uint8_t> hqb((size_t) cpu::MAXT * cpu::kNativeHBytes);
        for (int ni = 0; ni < 4; ++ni) for (int v = 0; v < NV; ++v) for (int e = 0; e < NE; ++e) {
            const int NT = kNts[ni];
            float* ff[cpu::MAXT]; float* so[cpu::MAXT]; const void* hq[cpu::MAXT]; const void* na[cpu::MAXT];
            float* gp[cpu::MAXT]; float* up[cpu::MAXT]; const cpu::ActQ* ap[cpu::MAXT]; const cpu::ActQ* a2p[cpu::MAXT];
            for (int t = 0; t < cpu::MAXT; ++t) {
                const size_t ai = ((size_t) v * NE + e) * cpu::MAXT + t;
                ff[t] = fb[t]; gp[t] = gb[t]; up[t] = ub[t];
                so[t] = ref[ni].data() + ai * cpu::H;
                hq[t] = hqb.data() + (size_t) t * cpu::kNativeHBytes;
                na[t] = act[ai].data(); ap[t] = &qact[ai]; a2p[t] = &a2[t];
            }
            if (gu_q2) {
                const int nbk = (int) (f.n_embd / 64);
                cpu::q2_rows_any(blobs[e].data(), f.gu_row, nbk, ap, NT, gp, 0, (int) f.n_ff);
                cpu::q2_rows_any(blobs[e].data() + f.up_off, f.gu_row, nbk, ap, NT, up, 0, (int) f.n_ff);
                for (int t = 0; t < NT; ++t)
                    for (int r = 0; r < (int) f.n_ff; ++r) fb[t][r] = (gb[t][r] / (1.f + std::exp(-gb[t][r]))) * ub[t][r];
            } else {
                cpu::native_gu_rows(f, blobs[e].data(), na, NT, ff, 0, (int) f.n_ff);
            }
            if (d_q2) {
                for (int t = 0; t < NT; ++t) cpu::act_quant_any(fb[t], cpu::FF, a2[t]);
                cpu::q2_rows_any(blobs[e].data() + f.down_off, f.d_row, (int) (f.n_ff / 64), a2p, NT, so, 0, (int) f.n_embd);
            } else {
                for (int t = 0; t < NT; ++t) cpu::native_quant_h(f, fb[t], (void*) hq[t]);
                cpu::native_down_rows(f, blobs[e].data(), hq, NT, so, 0, (int) f.n_embd);
            }
        }
    }
    std::vector<float> out((size_t) 16 * cpu::MAXT * cpu::H);
    long long checks = 0;
    for (int workers : {1, 2, 3, 5, 7}) for (bool host : {false, true}) for (int tasks : {0, 1, 41, 128, 256}) {
        cpu::ExpertPool pool(workers, false, host, cpu::PoolAffinity::All, tasks);
        for (int it = 0; it < iters; ++it) {
            // a decode-like sequence: a different layer variant, expert subset and token count every call
            const int v = (int) (rng() % NV);
            const int n = 1 + (int) (rng() % 12);
            std::vector<int> ex((size_t) n);
            for (int k = 0; k < n; ++k) ex[(size_t) k] = (int) ((rng() + (unsigned) k * 7u) % NE);   // may repeat: output buffers stay distinct
            std::vector<cpu::ExpertJobMulti> jobs((size_t) n);
            std::fill(out.begin(), out.end(), std::numeric_limits<float>::quiet_NaN());
            for (int k = 0; k < n; ++k) {
                jobs[(size_t) k].blob = blobs[(size_t) ex[(size_t) k]].data();
                jobs[(size_t) k].nt = kNts[rng() % 4];
                for (int t = 0; t < jobs[(size_t) k].nt; ++t) {
                    const size_t ai = ((size_t) v * NE + (size_t) ex[(size_t) k]) * cpu::MAXT + (size_t) t;
                    jobs[(size_t) k].nact[t] = act[ai].data();
                    jobs[(size_t) k].act[t] = &qact[ai];
                    jobs[(size_t) k].out[t] = out.data() + ((size_t) k * cpu::MAXT + (size_t) t) * cpu::H;
                }
            }
            pool.run_split_multi_native(f, jobs.data(), n);
            for (int k = 0; k < n; ++k) for (int t = 0; t < jobs[(size_t) k].nt; ++t) {
                const size_t ai = ((size_t) v * NE + (size_t) ex[(size_t) k]) * cpu::MAXT + (size_t) t;
                const int ni = jobs[(size_t) k].nt == 1 ? 0 : jobs[(size_t) k].nt == 2 ? 1 : jobs[(size_t) k].nt == 4 ? 2 : 3;
                const float* want = ref[ni].data() + ai * cpu::H;
                const float* got = jobs[(size_t) k].out[t];
                if (std::memcmp(want, got, (size_t) cpu::H * sizeof(float)) != 0) {
                    int bad = 0;
                    for (int i = 0; i < cpu::H; ++i) if (std::memcmp(want + i, got + i, 4) != 0) ++bad;
                    std::fprintf(stderr, "MISMATCH gu=%d down=%d workers=%d host=%d tasks=%d iter=%d n=%d job=%d expert=%d tok=%d bad_elems=%d/%d\n",
                                 ps.gu, ps.d, workers, (int) host, tasks, it, n, k, ex[(size_t) k], t, bad, cpu::H);
                    return 1;
                }
                ++checks;
            }
        }
    }
    std::printf("pool_fuse_race_test: gu=%d down=%d PASS (%lld token outputs bit for bit)\n", ps.gu, ps.d, checks);
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    if (!cpu::cpu_avx1_ok()) { std::printf("pool_fuse_race_test: no AVX on this CPU, skipped\n"); return 0; }
    const int iters = argc > 1 ? std::atoi(argv[1]) : 200;
    const unsigned seed = argc > 2 ? (unsigned) std::atoi(argv[2]) : 12345u;
    const char* fe = std::getenv("STRATA_POOL_FUSE_PHASES");
    std::printf("pool_fuse_race_test: STRATA_POOL_FUSE_PHASES=%s iterations=%d\n", fe ? fe : "(unset)", iters);
    std::printf("isa: avx2=%d avx512=%d vnni=%d (the box runs AVX-512 VNNI; a lower tier here leaves its kernels untested)\n", (int) cpu::cpu_avx2_ok(), (int) cpu::cpu_avx512_ok(), (int) cpu::cpu_vnni_ok());
    int rc = 0;
    for (const Pass& ps : {Pass{GGML_TYPE_Q4_0, GGML_TYPE_Q4_0}, Pass{42, 42}, Pass{GGML_TYPE_IQ2_XS, 42}})
        rc |= run_pass(ps, iters, seed);
    return rc;
}
