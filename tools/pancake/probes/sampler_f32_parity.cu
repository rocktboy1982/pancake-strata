// tools/pancake/probes/sampler_f32_parity.cu - LEADS.md Part U U2b: device parity probe of the f32 clones (STRATA_SAMPLER_F32, STRATA_ROUTER_F32) against the f64 originals.
// Links src/kernels/cuda/sampler.cu and src/kernels/cuda/router_top10.cu and calls their public entry points, so the launch sites and the switches are tested as shipped.
//   1. DEFAULT: with no switch the clone launch counters stay 0 (the default path never calls a clone); forced on they count; a greedy request never launches a clone.
//   2. PARITY on random rows of the real vocabulary (default 248,320 logits, top_k 20 / 40 / 64, top_p, min_p, temperature, penalties off): f64 original and f32 clone on the
//      SAME logits, seed and counter; counts the rows whose token differs.  Expected: a boundary event only (u within about 2^-22 of a cumulative boundary or of the top_p
//      cut), so a rate near 1e-5 per row; the run fails above 1e-3.  Greedy (temperature 0) must match on every row.  Variants: quantised logits (many exact ties: the
//      selection is shared code, so a tie-order difference would show as a mismatch storm), STRATA_SPEC_GUMBEL noise (gumbel flag in SamplerParams).
//   3. LAW: toy logits, 64 identical rows, hundreds of thousands of counters; chi-square of each arm against the exact law (python floats of the same chain), total variation
//      between the two arms.
//   4. ROUTER: rows of 512 logits, k = 10 (the model's router): router_top10 (f64) against the portable f32 clone and the fast f32 clone: ids (as a set and in order), max relative
//      weight error, rows with bit-equal weights, weights sum to 1.
//   5. TIME: the sampler's tail and the router per launch, f64 and f32, on THIS card (a GTX 1660 Ti has FP64 at 1/32; the box's RX 7900 XT is a different card).
// Build and run (Windows PC, GTX 1660 Ti sm_75, from a VS BuildTools x64 prompt; see TEST_LEDGER.md T-1113):
//   nvcc -std=c++17 -O3 -arch=sm_75 -I include -I src tools/pancake/probes/sampler_f32_parity.cu src/kernels/cuda/sampler.cu src/kernels/cuda/router_top10.cu -o sampler_f32_parity.exe
//   sampler_f32_parity.exe [rows_per_set=4096] [vocab=248320]       (STRATA_SAMPLER_ONE_BLOCK=1 / STRATA_OLD_SAMPLER=1 select the other sampled paths: run it three times)
// Box (HIP, idle GPU only, TEST_LEDGER.md T-1114):
//   hipcc -O2 --offload-arch=gfx1100 -DSTRATA_USE_HIP=1 -include include/strata/platform/hip_compat/cuda_runtime.h -I include/strata/platform/hip_compat -I include -I src \
//     tools/pancake/probes/sampler_f32_parity.cu src/kernels/cuda/sampler.cu src/kernels/cuda/router_top10.cu -o /tmp/sampler_f32_parity
// Lines "RESULT key=value" are the machine output; the exit code is 0 only when every bound holds, 77 (ctest SKIP_RETURN_CODE) when there is no device.
// CTEST (CMakeLists.txt: sampler_f32_parity, sampler_f32_parity_one_block): `sampler_f32_parity --quick` = 4096 rows per set, 1500 law launches, fixed seeds, no timing
// section, about 10 s on a GTX 1660 Ti.  The bounds are the measured ones of TEST_LEDGER.md T-1111 / T-1113: sampled tail 0 .. 8 token mismatches per 1e6 rows per set
// (each one a draw within the f32 cumulative error of a boundary; the device probe cannot see the draw, so the bound is the count: ceil(8e-6 * rows), plus 3 for the
// tie-heavy sets which measured 3 in 65,536), greedy 0 mismatches, router ids 0 set and 0 order mismatches, max relative weight error 5e-7 (about 4 f32 ulps; measured 4.1e-7 in T-1113, 4.6e-7 at 65,536 rows on this card at the integration head, 4.1e-7 at 4096 rows).
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/sampler_f32.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <vector>

using namespace strata::kernels;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

static bool g_ok = true;
static void check(bool c, const char* what) {
    std::printf("RESULT check %s %s\n", what, c ? "PASS" : "FAIL");
    if (!c) g_ok = false;
}

__device__ __forceinline__ uint64_t splitmix(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// logits ~ scale * N(0,1) from the sum of four uniforms, a sparse boost (LLM heads have a few large logits), optionally quantised to 1/4 steps (exact ties)
__global__ void gen_logits(float* x, int V, int rows, uint64_t seed, int row0, float scale, int quant) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) rows * V) return;
    const int row = (int) (i / V), col = (int) (i % V);
    uint64_t h = splitmix(seed ^ ((uint64_t) (row0 + row) * 0xD6E8FEB86659FD93ull) ^ ((uint64_t) col * 0xA0761D6478BD642Full));
    float s = 0.0f;
    for (int j = 0; j < 4; ++j) s += (float) ((h >> (16 * j)) & 0xFFFF) * (1.0f / 65536.0f);
    float v = scale * (s - 2.0f) * 1.7320508f;
    const uint64_t h2 = splitmix(h);
    if ((h2 & 0xFFFF) < 10) v += 6.0f * (float) ((h2 >> 16) & 0xFFFF) * (1.0f / 65536.0f);
    if (quant) v = roundf(v * 4.0f) * 0.25f;
    x[i] = v;
}


static void run_sampler(const float* logits, int rows, int V, const SamplerParams& p, int* out, int f32) {
    sampler_f32_test_force(f32);
    sample_tokens(logits, rows, V, nullptr, 0, p, out, nullptr);
}

static std::vector<double> exact_law(const std::vector<float>& sel, float top_p, float min_p, float temperature) {
    const int k = (int) sel.size();
    double mx = sel[0];
    for (float v : sel) mx = std::max(mx, (double) v);
    int n = k;
    if (top_p < 1.0f) {
        double s = 0.0;
        for (float v : sel) s += std::exp((double) v - mx);
        double cum = 0.0;
        for (int i = 0; i < k; ++i) {
            cum += std::exp((double) sel[i] - mx) / s;
            if (cum >= (double) top_p) { n = i + 1; break; }
        }
    }
    if (min_p > 0.0f) {
        const float th = sel[0] + std::log(min_p);
        for (int i = 0; i < n; ++i) if (sel[i] < th) { n = i; break; }
    }
    const float inv_t = 1.0f / temperature;
    std::vector<double> e(n);
    double s = 0.0, m0 = (double) (sel[0] * inv_t);
    for (int i = 0; i < n; ++i) { e[i] = std::exp((double) (sel[i] * inv_t) - m0); s += e[i]; }
    for (double& v : e) v /= s;
    return e;
}

int main(int argc, char** argv) {
    const bool quick = argc > 1 && std::strcmp(argv[1], "--quick") == 0;
    const int rows_per_set = (argc > 1 && !quick) ? std::atoi(argv[1]) : 4096;
    const int V = argc > 2 ? std::atoi(argv[2]) : 248320;
    const int B = 64;   // rows per launch (the split path's kSplitMaxRows)
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("RESULT skip no device\n");
        return 77;
    }
    int dev = 0;
    CK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("RESULT device=%s vocab=%d rows_per_set=%d\n", prop.name, V, rows_per_set);
    float* d_logits = nullptr;
    int* d_o0 = nullptr;
    int* d_o1 = nullptr;
    CK(cudaMalloc(&d_logits, (size_t) B * V * sizeof(float)));
    CK(cudaMalloc(&d_o0, B * sizeof(int)));
    CK(cudaMalloc(&d_o1, B * sizeof(int)));
    std::vector<int> h0(B), h1(B);

    // ---- 1. default path never calls a clone
    {
        gen_logits<<<(unsigned) (((int64_t) B * V + 255) / 256), 256>>>(d_logits, V, B, 1, 0, 3.0f, 0);
        CK(cudaDeviceSynchronize());
        SamplerParams p;
        p.seed = 11;
        sampler_f32_test_force(-1);
        const unsigned long long before = sampler_f32_launches();
        const bool env_on = sf32::env_on("STRATA_SAMPLER_F32");
        sample_tokens(d_logits, B, V, nullptr, 0, p, d_o0, nullptr);
        sampler_f32_test_force(0);
        sample_tokens(d_logits, B, V, nullptr, 0, p, d_o0, nullptr);
        if (!env_on) check(sampler_f32_launches() == before, "default_launches_no_clone");
        sampler_f32_test_force(1);
        const unsigned long long a = sampler_f32_launches();
        sample_tokens(d_logits, B, V, nullptr, 0, p, d_o1, nullptr);
        check(sampler_f32_launches() > a, "switch_on_launches_clone");
        SamplerParams g = p;
        g.temperature = 0.0f;
        const unsigned long long b = sampler_f32_launches();
        sample_tokens(d_logits, B, V, nullptr, 0, g, d_o1, nullptr);
        check(sampler_f32_launches() == b, "greedy_never_launches_clone");
        router_f32_test_force(-1);
    }

    struct Set { const char* name; SamplerParams p; float scale; int quant; };
    std::vector<Set> sets;
    auto mk = [](int k, float tp, float mp, float t, bool gumbel = false) {
        SamplerParams p;
        p.top_k = k; p.top_p = tp; p.min_p = mp; p.temperature = t; p.gumbel = gumbel;
        return p;
    };
    sets.push_back({"k20_p0.95_t0.7", mk(20, 0.95f, 0.0f, 0.7f), 3.0f, 0});
    sets.push_back({"k40_p0.9_minp0.05_t1.3", mk(40, 0.9f, 0.05f, 1.3f), 3.0f, 0});
    sets.push_back({"k64_p1_t1", mk(64, 1.0f, 0.0f, 1.0f), 2.0f, 0});
    sets.push_back({"k20_p0.95_t0.7_quant_ties", mk(20, 0.95f, 0.0f, 0.7f), 3.0f, 1});
    sets.push_back({"k64_p1_t1_quant_ties", mk(64, 1.0f, 0.0f, 1.0f), 1.0f, 1});
    sets.push_back({"k20_p0.95_t0.7_gumbel", mk(20, 0.95f, 0.0f, 0.7f, true), 3.0f, 0});
    sets.push_back({"k20_greedy_t0", mk(20, 0.95f, 0.0f, 0.0f), 3.0f, 0});
    sets.push_back({"k1_t1", mk(1, 1.0f, 0.0f, 1.0f), 3.0f, 0});
    long total_rows = 0, total_mismatch = 0;
    for (const Set& s : sets) {
        long mism = 0, rows = 0;
        for (int row0 = 0; row0 < rows_per_set; row0 += B) {
            gen_logits<<<(unsigned) (((int64_t) B * V + 255) / 256), 256>>>(d_logits, V, B, 0xC0FFEEull, row0, s.scale, s.quant);
            SamplerParams p = s.p;
            p.seed = 0x5EEDull + (uint64_t) row0;
            p.counter = (uint64_t) row0 * 7919u;
            run_sampler(d_logits, B, V, p, d_o0, 0);
            run_sampler(d_logits, B, V, p, d_o1, 1);
            CK(cudaMemcpy(h0.data(), d_o0, B * sizeof(int), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h1.data(), d_o1, B * sizeof(int), cudaMemcpyDeviceToHost));
            for (int i = 0; i < B && row0 + i < rows_per_set; ++i) { rows++; mism += h0[i] != h1[i]; }
        }
        std::printf("RESULT sampler set=%s rows=%ld mismatch=%ld rate=%.3g\n", s.name, rows, mism, rows ? (double) mism / rows : 0.0);
        if (s.p.temperature == 0.0f) check(mism == 0, "greedy_all_rows_equal");
        else {
            total_rows += rows; total_mismatch += mism;
            // ledger bound: 0 .. 8 mismatches per 1e6 rows (boundary events), +3 for the tie-heavy sets (T-1113 measured 3 in 65,536)
            const long allowed = (long) std::ceil(8e-6 * (double) rows) + (s.quant ? 3 : 0);
            std::printf("RESULT sampler set=%s allowed=%ld\n", s.name, allowed);
            check(mism <= allowed, s.name);
        }
    }
    check(total_rows > 0 && (double) total_mismatch / (double) total_rows < 1e-4, "sampler_mismatch_rate_below_1e-4");

    // ---- 3. the law on toy logits
    {
        const std::vector<float> sel = {5.0f, 4.6f, 4.2f, 4.2f, 3.9f, 3.0f, 2.2f, 2.0f, 1.1f, 0.5f, 0.0f, -1.0f};
        const int K = (int) sel.size();
        float* d_toy = nullptr;
        CK(cudaMalloc(&d_toy, (size_t) B * K * sizeof(float)));
        std::vector<float> toy((size_t) B * K);
        for (int r = 0; r < B; ++r) for (int j = 0; j < K; ++j) toy[(size_t) r * K + j] = sel[j];
        CK(cudaMemcpy(d_toy, toy.data(), toy.size() * sizeof(float), cudaMemcpyHostToDevice));
        SamplerParams p = mk(K, 0.9f, 0.0f, 1.0f);
        const std::vector<double> law = exact_law(sel, p.top_p, p.min_p, p.temperature);
        const int launches = quick ? 1500 : 6000;
        std::vector<double> cnt0(K, 0.0), cnt1(K, 0.0);
        for (int l = 0; l < launches; ++l) {
            p.seed = 77;
            p.counter = (uint64_t) l * B;
            run_sampler(d_toy, B, K, p, d_o0, 0);
            run_sampler(d_toy, B, K, p, d_o1, 1);
            CK(cudaMemcpy(h0.data(), d_o0, B * sizeof(int), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h1.data(), d_o1, B * sizeof(int), cudaMemcpyDeviceToHost));
            for (int i = 0; i < B; ++i) { cnt0[h0[i]] += 1; cnt1[h1[i]] += 1; }
        }
        const double N = (double) launches * B;
        auto chi = [&](const std::vector<double>& c, int& df) {
            double x = 0.0;
            df = -1;
            for (size_t i = 0; i < law.size(); ++i) if (law[i] * N >= 5.0) { x += (c[i] - law[i] * N) * (c[i] - law[i] * N) / (law[i] * N); ++df; }
            return x;
        };
        int df0, df1;
        const double c0 = chi(cnt0, df0), c1 = chi(cnt1, df1);
        const double crit = df0 * std::pow(1 - 2.0 / (9 * df0) + 3.719 * std::sqrt(2.0 / (9 * df0)), 3);   // Wilson-Hilferty, p ~ 1e-4
        double tv = 0.0;
        for (int i = 0; i < K; ++i) tv += std::fabs(cnt0[i] - cnt1[i]);
        std::printf("RESULT law draws=%.0f chi2_f64=%.3f chi2_f32=%.3f df=%d crit=%.3f tv_f32_vs_f64=%.3g\n", N, c0, c1, df0, crit, 0.5 * tv / N);
        check(c0 < crit, "law_f64_chi2");
        check(c1 < crit, "law_f32_chi2");
        check(0.5 * tv / N < 2e-3, "law_tv_f32_vs_f64");
        cudaFree(d_toy);
    }

    // ---- 4. the router
    {
        const int n = 512, k = 10, R = rows_per_set;
        float* d_x = nullptr;
        int *d_i0, *d_i1, *d_i2;
        float *d_w0, *d_w1, *d_w2;
        CK(cudaMalloc(&d_x, (size_t) R * n * sizeof(float)));
        CK(cudaMalloc(&d_i0, (size_t) R * k * sizeof(int)));
        CK(cudaMalloc(&d_i1, (size_t) R * k * sizeof(int)));
        CK(cudaMalloc(&d_i2, (size_t) R * k * sizeof(int)));
        CK(cudaMalloc(&d_w0, (size_t) R * k * sizeof(float)));
        CK(cudaMalloc(&d_w1, (size_t) R * k * sizeof(float)));
        CK(cudaMalloc(&d_w2, (size_t) R * k * sizeof(float)));
        for (int quant = 0; quant < 2; ++quant) {
            gen_logits<<<(unsigned) (((int64_t) R * n + 255) / 256), 256>>>(d_x, n, R, 0xBEEFull, 0, 2.0f, quant);
            CK(cudaDeviceSynchronize());
            router_f32_test_force(-1);
            const unsigned long long l0 = router_f32_launches();
            router_top10(d_x, R, n, k, d_i0, d_w0, nullptr);   // no switch: the f64 kernel
            check(router_f32_launches() == l0 || sf32::env_on("STRATA_ROUTER_F32"), "router_default_no_clone");
            const bool v0 = router_top10_f32_variant(d_x, R, n, k, d_i1, d_w1, nullptr, 0);
            const bool v1 = router_top10_f32_variant(d_x, R, n, k, d_i2, d_w2, nullptr, 1);
            CK(cudaDeviceSynchronize());
            check(v0 && v1, "router_f32_variants_launch");
            std::vector<int> i0((size_t) R * k), i1(i0), i2(i0);
            std::vector<float> w0((size_t) R * k), w1(w0), w2(w0);
            CK(cudaMemcpy(i0.data(), d_i0, i0.size() * sizeof(int), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(i1.data(), d_i1, i1.size() * sizeof(int), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(i2.data(), d_i2, i2.size() * sizeof(int), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(w0.data(), d_w0, w0.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(w1.data(), d_w1, w1.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(w2.data(), d_w2, w2.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int var = 0; var < 2; ++var) {
                const std::vector<int>& ii = var ? i2 : i1;
                const std::vector<float>& ww = var ? w2 : w1;
                long set_mis = 0, ord_mis = 0, bit_eq = 0;
                double maxrel = 0.0, maxsum = 0.0;
                for (int r = 0; r < R; ++r) {
                    std::set<int> a(i0.begin() + (size_t) r * k, i0.begin() + (size_t) (r + 1) * k), b(ii.begin() + (size_t) r * k, ii.begin() + (size_t) (r + 1) * k);
                    set_mis += a != b;
                    bool same = true, bits = true;
                    double sum = 0.0;
                    for (int j = 0; j < k; ++j) {
                        const size_t o = (size_t) r * k + j;
                        same = same && i0[o] == ii[o];
                        uint32_t x, y;
                        std::memcpy(&x, &w0[o], 4);
                        std::memcpy(&y, &ww[o], 4);
                        bits = bits && x == y;
                        maxrel = std::max(maxrel, std::fabs((double) ww[o] - (double) w0[o]) / std::max((double) w0[o], 1e-30));
                        sum += ww[o];
                    }
                    ord_mis += !same;
                    bit_eq += bits;
                    maxsum = std::max(maxsum, std::fabs(sum - 1.0));
                }
                std::printf("RESULT router variant=%s quant=%d rows=%d set_mismatch=%ld order_mismatch=%ld rows_bit_equal_weights=%ld max_rel_weight_err=%.3g max_abs_sum_minus_1=%.3g\n",
                            var ? "fast_f32" : "portable_f32", quant, R, set_mis, ord_mis, bit_eq, maxrel, maxsum);
                check(set_mis == 0, var ? "router_fast_f32_id_set_equal" : "router_portable_f32_id_set_equal");
                check(ord_mis == 0, var ? "router_fast_f32_id_order_equal" : "router_portable_f32_id_order_equal");
                check(maxrel < 5e-7, var ? "router_fast_f32_weight_rel_err_below_5e-7" : "router_portable_f32_weight_rel_err_below_5e-7");
                check(maxsum < 1e-5, "router_weights_sum_to_1");
            }
        }
        // ---- 5. time
        if (quick) goto done;
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        const int iters = 400;
        auto timeit = [&](auto&& fn) {
            fn();
            CK(cudaDeviceSynchronize());
            CK(cudaEventRecord(e0));
            for (int i = 0; i < iters; ++i) fn();
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            return 1000.0 * ms / iters;
        };
        const int Rt = 1;
        const double r64 = timeit([&] { router_f32_test_force(0); router_top10(d_x, Rt, n, k, d_i0, d_w0, nullptr); });
        const double r32a = timeit([&] { router_top10_f32_variant(d_x, Rt, n, k, d_i1, d_w1, nullptr, 0); });
        const double r32b = timeit([&] { router_top10_f32_variant(d_x, Rt, n, k, d_i2, d_w2, nullptr, 1); });
        std::printf("RESULT time router_us f64=%.2f f32_portable=%.2f f32_fast=%.2f (1 row, includes the launch)\n", r64, r32a, r32b);
        gen_logits<<<(unsigned) (((int64_t) 1 * V + 255) / 256), 256>>>(d_logits, V, 1, 5, 0, 3.0f, 0);
        SamplerParams p = mk(20, 0.95f, 0.0f, 0.7f);
        const double s64 = timeit([&] { run_sampler(d_logits, 1, V, p, d_o0, 0); });
        const double s32 = timeit([&] { run_sampler(d_logits, 1, V, p, d_o1, 1); });
        std::printf("RESULT time sampler_us f64=%.2f f32=%.2f (1 row, vocab %d, whole sample_tokens incl. the sync of the null stream)\n", s64, s32, V);
    }
  done:
    std::printf("RESULT overall %s\n", g_ok ? "PASS" : "FAIL");
    return g_ok ? 0 : 1;
}
