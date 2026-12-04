// src/kernels/cpu/iq3s_mr_parity.cpp - STRATA_CPU_IQ3S_MULTIROW (code lead D): the decode-once IQ3_S / IQ3_XXS gate/up rows against the rows the engine runs
// today, bit for bit, and their time.  No GPU, no model: random blocks (every grid index, sign pattern and scale occurs) and activations quantized the
// way the engine quantizes them.
//
//     iq3s_mr_parity
//         for every variant this CPU runs (grid gather or not, AVX-VNNI where present), IQ3_S and IQ3_XXS, 1..8 tokens, the sign form and the u8 form
//         and the default rule, row ranges of one row, an odd start and a tail, geometries n = 256 / 768 / 2560: each token's rows of
//         iq3s_mr_gu_rows_v (multi-token order) == iq256_gu_rows_v's, memcmp; one token in ggml's order == iq256_gu_rows_exact_one's; every token of a
//         group == the same token alone; plus an exhaustive block set (all 512 / 256 grid indices x extreme activations) that would expose an int16
//         saturation in the u8 form.  Exit 1 on any difference.
//     iq3s_mr_parity --dispatch [21|18]
//         the engine's native_gu_rows on an expert, 1..6 tokens: a hash of the outputs and the new kernel's counters; run it with STRATA_CPU_IQ3S_MULTIROW unset / 1 / 2
//         and compare the hash (tools: iq3dev/cpu).
//     iq3s_mr_parity --bench [--cpu N] [--mb 256] [--reps 5] [--nt 1,2,4,6]
//         ms per expert, us per block-row and per token-row, one thread, --mb MB of IQ3_S expert blobs (the weights stream from DRAM): the engine's rows
//         (iq256_gu_rows) against the new kernel in the sign form, the u8 form and its default rule, for each token count; ggml's order for one token
//         against iq256_gu_rows_exact_one.  INDICATIVE only: the numbers are this CPU's (the PC is not the Zen 3 of the box).
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/native_expert.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sched.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace cpu = strata::kernels::cpu;
using Clock = std::chrono::steady_clock;

namespace {

int g_fail = 0;
long g_compared = 0;
bool g_require_varied = true;   // off for the exhaustive block sets (+-127 activations can cancel to all zeros)   // token-row vectors compared
#define CHECK(cond, ...)                                                                          \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            ++g_fail;                                                                             \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                                      \
            std::printf(__VA_ARGS__);                                                             \
            std::printf("\n");                                                                    \
        }                                                                                         \
    } while (0)

constexpr int kMaxNt = 8;

int block_bytes(int type) { return type == 21 ? 110 : 98; }

// a random finite fp16 scale (never inf / nan): d in about [2^-8, 2^1]
uint16_t rand_half(std::mt19937& rng) {
    const uint32_t e = 7 + rng() % 9;   // exponent 7..15 (biased 15 = 1.0)
    return (uint16_t) ((rng() & 1u) << 15 | e << 10 | (rng() & 0x3ffu));
}

// rows of `nb` random blocks of a type: random bytes everywhere but the f16 d
void fill_rows(std::vector<uint8_t>& w, int type, int rows, int nb, std::mt19937& rng) {
    const int bb = block_bytes(type);
    w.assign((size_t) rows * nb * bb, 0);
    for (auto& b : w) b = (uint8_t) rng();
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < nb; ++i) {
            const uint16_t d = rand_half(rng);
            std::memcpy(&w[((size_t) r * nb + i) * bb], &d, 2);
        }
}

struct Acts {
    std::vector<std::vector<uint8_t>> buf;   // per token: n/256 block_q8_K (292 bytes each)
    const void* ptr[kMaxNt];
};

void make_acts(Acts& a, int nt, int n, std::mt19937& rng, int mode) {
    a.buf.assign((size_t) nt, std::vector<uint8_t>((size_t) (n / 256) * 292));
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) n);
    for (int t = 0; t < nt; ++t) {
        for (int i = 0; i < n; ++i) {
            if (mode == 0) x[(size_t) i] = nd(rng) * (1.f + (float) (rng() % 4));
            else if (mode == 1) x[(size_t) i] = (rng() & 1) ? 1.f : -1.f;           // every q = +-127
            else x[(size_t) i] = ((i + t) & 1) ? 1.f : -1.f;                         // alternating +-127
        }
        cpu::q8k_quant_avx2(x.data(), a.buf[(size_t) t].data(), n);
        a.ptr[t] = a.buf[(size_t) t].data();
    }
}

// the block set that holds every grid index: IQ3_S (512 indices: qs byte + qh bit), IQ3_XXS (256: the qs bytes), each at the largest scale
void fill_exhaustive(std::vector<uint8_t>& w, int type, int& rows, int nb, std::mt19937& rng) {
    const int bb = block_bytes(type);
    const int groups = type == 21 ? 512 : 256;                     // grid indices
    const int per_block = type == 21 ? 64 : 64;                    // index slots a block
    const int blocks_needed = (groups + per_block - 1) / per_block;
    rows = std::max(2, (blocks_needed * 2 + nb - 1) / nb);
    fill_rows(w, type, rows, nb, rng);
    int idx = 0;
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < nb; ++i) {
            uint8_t* b = &w[((size_t) r * nb + i) * bb];
            if (type == 21) {   // qs[64] at 2, qh[8] at 66, signs[32] at 74, scales[4] at 106
                for (int k = 0; k < 64; ++k) {
                    const int g = (idx + k) % 512;
                    b[2 + k] = (uint8_t) (g & 255);
                    const int blk32 = k / 8, bit = k % 8;           // qh byte (k / 8), bit k % 8: the 9th bit of index k of that 32-value half
                    if (bit == 0) b[66 + blk32] = 0;
                    b[66 + blk32] = (uint8_t) (b[66 + blk32] | ((g >> 8) & 1) << bit);
                }
                std::memset(b + 106, 0xff, 4);                      // scales 15 / 15
            } else {            // IQ3_XXS: qs[64] at 2, then 8 x u32 (4 x 7-bit sign index + 4-bit scale) at 66
                for (int k = 0; k < 64; ++k) b[2 + k] = (uint8_t) ((idx + k) % 256);
                for (int j = 0; j < 8; ++j) {
                    uint32_t aux = 0xf0000000u | (uint32_t) (rng() & 0x0fffffffu);
                    std::memcpy(b + 66 + 4 * j, &aux, 4);           // scale 15
                }
            }
            idx += 64;
        }
}

struct Case {
    int type, n, rows, nt;
    int variant;
};

bool same_bits(const float* a, const float* b, size_t n) {
    ++g_compared;
    // a vector of identical values (all -12345 = never written, or all zero) would prove nothing
    bool varied = false;
    for (size_t i = 1; i < n && !varied; ++i) varied = a[i] != a[0];
    if (g_require_varied && n > 3 && !varied) { ++g_fail; std::printf("FAIL: a compared vector of %zu rows holds one value (%g)\n", n, (double) a[0]); }
    for (size_t i = 0; i < n; ++i)
        if (!std::isfinite(a[i]) || a[i] == -12345.f) { ++g_fail; std::printf("FAIL: non-finite or unwritten value %g at %zu\n", (double) a[i], i); break; }
    return std::memcmp(a, b, n * sizeof(float)) == 0;
}

// ff buffers of nt tokens x rows
struct Out {
    std::vector<float> v;
    float* ptr[kMaxNt];
    Out(int nt, int rows) : v((size_t) nt * rows, -12345.f) {
        for (int t = 0; t < nt; ++t) ptr[t] = v.data() + (size_t) t * rows;
    }
};

void test_geometry(int type, int n, int rows, const std::vector<uint8_t>& w, const Acts& acts_all, int nt_max, int variant, const char* tag) {
    const int nb = n / 256;
    const size_t gu_row = (size_t) nb * block_bytes(type);
    // gate rows at 0, up rows after `rows` rows (one expert blob: [gate | up])
    const size_t up_off = (size_t) rows * gu_row;
    const uint8_t* blob = w.data();   // w holds 2 * rows rows
    const int ranges[][2] = {{0, rows}, {1, 2}, {rows - 1, rows}, {3, std::min(rows, 12)}, {rows / 2, rows}, {0, 1}};
    for (int nt = 1; nt <= nt_max; ++nt) {
        Out ref(nt, rows);
        cpu::iq256_gu_rows_v(variant, type, blob, gu_row, up_off, n, acts_all.ptr, nt, ref.ptr, 0, rows);
        for (int u8 : {-1, 0, 1}) {
            for (const auto& rg : ranges) {
                if (rg[1] <= rg[0]) continue;
                Out got(nt, rows);
                cpu::iq3s_mr_gu_rows_v(variant, u8, false, type, blob, gu_row, up_off, n, acts_all.ptr, nt, got.ptr, rg[0], rg[1]);
                for (int t = 0; t < nt; ++t) {
                    const bool ok = same_bits(got.ptr[t] + rg[0], ref.ptr[t] + rg[0], (size_t) (rg[1] - rg[0]));
                    CHECK(ok, "%s type %d n %d nt %d u8 %d variant %d rows [%d,%d) token %d: differs from iq256_gu_rows", tag, type, n, nt, u8, variant, rg[0], rg[1], t);
                    // rows outside the range are untouched
                    for (int r = 0; r < rows; ++r)
                        if (r < rg[0] || r >= rg[1]) CHECK(got.ptr[t][r] == -12345.f, "%s: wrote outside the range (row %d)", tag, r);
                }
            }
        }
        // a token of a group == the same token alone (the engine's #152 property of the multi-token rows)
        if (nt > 1) {
            for (int t = 0; t < nt; ++t) {
                Out alone(1, rows), grp(nt, rows);
                const void* one[1] = {acts_all.ptr[t]};
                cpu::iq3s_mr_gu_rows_v(variant, -1, false, type, blob, gu_row, up_off, n, one, 1, alone.ptr, 0, rows);
                cpu::iq3s_mr_gu_rows_v(variant, -1, false, type, blob, gu_row, up_off, n, acts_all.ptr, nt, grp.ptr, 0, rows);
                CHECK(same_bits(alone.ptr[0], grp.ptr[t], (size_t) rows), "%s type %d nt %d token %d: alone != in the group", tag, type, nt, t);
            }
        }
    }
    // one token in ggml's order == the exact one-token rows (iq256_gu_rows_exact_one runs the calling thread's variant)
    if (variant == cpu::iq256_variant()) {
        Out ref(1, rows), got(1, rows);
        cpu::iq256_gu_rows_exact_one(type, blob, gu_row, up_off, n, acts_all.ptr[0], ref.ptr[0], 0, rows);
        for (int u8 : {-1, 0, 1}) {
            Out g2(1, rows);
            cpu::iq3s_mr_gu_rows_v(variant, u8, true, type, blob, gu_row, up_off, n, acts_all.ptr, 1, g2.ptr, 0, rows);
            CHECK(same_bits(g2.ptr[0], ref.ptr[0], (size_t) rows), "%s type %d n %d: ggml-order one token (u8 %d) != iq256_gu_rows_exact_one", tag, type, n, u8);
        }
        (void) got;
    }
}

int variants_list(int* out) {
    // every combination of the bits this CPU runs: gather, vnni
    const int have = cpu::iq256_variants();
    int c = 0;
    for (int g = 0; g < 2; ++g)
        for (int v = 0; v < 2; ++v) {
            if (v && !(have & cpu::kIq256Vnni)) continue;
            out[c++] = (g ? cpu::kIq256Gather : 0) | (v ? cpu::kIq256Vnni : 0);
        }
    return c;
}

int run_parity() {
    std::mt19937 rng(20261203);
    int vars[4];
    const int nvar = variants_list(vars);
    std::printf("iq3s_mr_parity: variants run: %d (gather x vnni: %s)\n", nvar, (cpu::iq256_variants() & cpu::kIq256Vnni) ? "AVX-VNNI present" : "no AVX-VNNI");
    for (int type : {21, 18}) {
        g_require_varied = true;
        for (int n : {256, 768, 2560}) {
            const int nb = n / 256, rows = 20;
            std::vector<uint8_t> w;
            fill_rows(w, type, 2 * rows, nb, rng);
            for (int am = 0; am < 3; ++am) {
                g_require_varied = am == 0;   // (+-127 activations can cancel to all zeros)
                Acts a;
                make_acts(a, kMaxNt, n, rng, am);
                for (int vi = 0; vi < nvar; ++vi) {
                    char tag[64];
                    std::snprintf(tag, sizeof tag, "random acts%d", am);
                    test_geometry(type, n, rows, w, a, kMaxNt, vars[vi], tag);
                }
            }
        }
        g_require_varied = false;
        // exhaustive: every grid index, the largest scales, +-127 activations (an int16 saturation of the u8 form would show here)
        for (int sgn_bits = 0; sgn_bits < 3; ++sgn_bits) {
            const int n = 512, nb = 2;
            int rows = 0;
            std::vector<uint8_t> half;
            fill_exhaustive(half, type, rows, nb, rng);
            std::vector<uint8_t> w(half.size() * 2);
            std::memcpy(w.data(), half.data(), half.size());
            std::memcpy(w.data() + half.size(), half.data(), half.size());
            if (sgn_bits == 1)       // all sign bytes set / clear (IQ3_S: signs at 74; IQ3_XXS: the 7-bit indices carry them)
                for (size_t off = 0; off + block_bytes(type) <= w.size(); off += (size_t) block_bytes(type))
                    if (type == 21) std::memset(&w[off + 74], 0xff, 32);
            if (sgn_bits == 2)
                for (size_t off = 0; off + block_bytes(type) <= w.size(); off += (size_t) block_bytes(type))
                    if (type == 21) std::memset(&w[off + 74], 0x00, 32);
            for (int am = 1; am < 3; ++am) {
                Acts a;
                make_acts(a, kMaxNt, n, rng, am);
                for (int vi = 0; vi < nvar; ++vi) test_geometry(type, n, rows, w, a, kMaxNt, vars[vi], "exhaustive");
            }
        }
    }
    std::printf("iq3s_mr_parity: %ld token-row vectors compared bit for bit, %d failures\n", g_compared, g_fail);
    return g_fail == 0 ? 0 : 1;
}

// ---------------------------------------------------------------- bench
void pin(int cpu_id) {
    if (cpu_id < 0) return;
#if defined(_WIN32)
    SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1 << cpu_id);
#else
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(cpu_id, &s);
    sched_setaffinity(0, sizeof s, &s);
#endif
}

int run_bench(int argc, char** argv) {
    int cpu_id = -1, mb = 256, reps = 5;
    std::vector<int> nts = {1, 2, 3, 4, 5, 6};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--cpu" && i + 1 < argc) cpu_id = std::atoi(argv[++i]);
        else if (a == "--mb" && i + 1 < argc) mb = std::atoi(argv[++i]);
        else if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (a == "--nt" && i + 1 < argc) {
            nts.clear();
            for (char* p = argv[++i]; *p;) {
                nts.push_back(std::atoi(p));
                while (*p && *p != ',') ++p;
                if (*p == ',') ++p;
            }
        }
    }
    pin(cpu_id);
    const int type = 21, n = 2560, rows = 640, nb = n / 256;
    const size_t gu_row = (size_t) nb * 110, up_off = (size_t) rows * gu_row, blob_bytes = 2 * up_off;
    const int nexp = std::max(2, (int) ((size_t) mb * 1024 * 1024 / blob_bytes));
    std::mt19937 rng(7);
    std::vector<uint8_t> w;
    fill_rows(w, type, 2 * rows * nexp, nb, rng);
    Acts a;
    make_acts(a, kMaxNt, n, rng, 0);
    const int variant = cpu::iq256_variant();
    std::printf("iq3s_mr_parity --bench: IQ3_S gate/up, n %d, %d rows, %d experts (%.0f MiB), variant gather %d vnni %d, one thread%s. INDICATIVE (this CPU, not the box's Zen 3)\n", n, rows, nexp,
                (double) w.size() / (1024 * 1024), (variant & cpu::kIq256Gather) ? 1 : 0, (variant & cpu::kIq256Vnni) ? 1 : 0, cpu_id >= 0 ? " (pinned)" : "");
    std::printf("%-3s %-26s %9s %12s %14s %9s   (median of %d interleaved rounds; vs engine = median per-round ratio, >1 is faster)\n", "N", "kernel", "ms/expert", "us/block-row", "us/token-row", "vs engine", reps);
    std::vector<float> ffbuf((size_t) kMaxNt * rows);
    float* ff[kMaxNt];
    for (int t = 0; t < kMaxNt; ++t) ff[t] = ffbuf.data() + (size_t) t * rows;
    const double block_rows = (double) nexp * rows * 2 * nb;   // blocks decoded a pass
    // The kernels of one token count are timed in ROUNDS, each round running every kernel once over the whole set in turn, so a busy machine slows all
    // of them together; a kernel's time is the median of its rounds, and the ratio to the engine's rows is the median of the per-round ratios.
    using Fn = std::function<void(const uint8_t*)>;
    auto rounds = [&](const std::vector<Fn>& fns, std::vector<double>& med, std::vector<double>& ratio) {
        std::vector<std::vector<double>> t(fns.size());
        for (int r = 0; r < reps; ++r)
            for (size_t k = 0; k < fns.size(); ++k) {
                const auto t0 = Clock::now();
                for (int e = 0; e < nexp; ++e) fns[k](w.data() + (size_t) e * blob_bytes);
                t[k].push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            }
        med.assign(fns.size(), 0);
        ratio.assign(fns.size(), 0);
        for (size_t k = 0; k < fns.size(); ++k) {
            std::vector<double> v = t[k], q;
            std::sort(v.begin(), v.end());
            med[k] = v[v.size() / 2];
            for (int r = 0; r < reps; ++r) q.push_back(t[0][(size_t) r] / t[k][(size_t) r]);
            std::sort(q.begin(), q.end());
            ratio[k] = q[q.size() / 2];
        }
    };
    for (int nt : nts) {
        if (nt < 1 || nt > kMaxNt) continue;
        std::vector<std::pair<const char*, Fn>> k;
        k.push_back({"engine iq256_gu_rows", [&, nt](const uint8_t* b) { cpu::iq256_gu_rows_v(variant, type, b, gu_row, up_off, n, a.ptr, nt, ff, 0, rows); }});
        k.push_back({"mr sign form", [&, nt](const uint8_t* b) { cpu::iq3s_mr_gu_rows_v(variant, 0, false, type, b, gu_row, up_off, n, a.ptr, nt, ff, 0, rows); }});
        k.push_back({"mr u8 form", [&, nt](const uint8_t* b) { cpu::iq3s_mr_gu_rows_v(variant, 1, false, type, b, gu_row, up_off, n, a.ptr, nt, ff, 0, rows); }});
        k.push_back({"mr default rule", [&, nt](const uint8_t* b) { cpu::iq3s_mr_gu_rows_v(variant, -1, false, type, b, gu_row, up_off, n, a.ptr, nt, ff, 0, rows); }});
        if (nt == 1) {
            k.push_back({"exact_one (ggml order)", [&](const uint8_t* b) { cpu::iq256_gu_rows_exact_one(type, b, gu_row, up_off, n, a.ptr[0], ff[0], 0, rows); }});
            k.push_back({"mr ggml order", [&](const uint8_t* b) { cpu::iq3s_mr_gu_rows_v(variant, -1, true, type, b, gu_row, up_off, n, a.ptr, 1, ff, 0, rows); }});
        }
        std::vector<Fn> fns;
        for (auto& e : k) fns.push_back(e.second);
        std::vector<double> med, ratio;
        rounds(fns, med, ratio);
        for (size_t i2 = 0; i2 < k.size(); ++i2)
            std::printf("%-3d %-26s %9.4f %12.5f %14.5f %8.2fx\n", nt, k[i2].first, med[i2] / nexp, med[i2] * 1000.0 / block_rows, med[i2] * 1000.0 / block_rows / nt, ratio[i2]);
    }
    return 0;
}

// --dispatch: the engine's own entry (native_gu_rows) on an IQ3_S (or IQ3_XXS) expert, 1..6 tokens, whole rows and a tail range: a hash of the outputs
// and the kernel's counters.  Run it with STRATA_CPU_IQ3S_MULTIROW unset, 1 and 2: the hash line must be the same, the counters say which calls took the
// new kernel (1: the groups, 2: and a lone token where ggml's AVX2 dot is the exact one).
int run_dispatch(int gu_type) {
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(gu_type, 20, 2560, 640, f, err)) {
        std::printf("native_fmt(%d, 20) refused: %s\n", gu_type, err.c_str());
        return 1;
    }
    std::mt19937 rng(99);
    std::vector<uint8_t> blob(f.bytes + 64);
    for (auto& b : blob) b = (uint8_t) rng();
    const int nb = 2560 / 256, bb = block_bytes(gu_type);
    for (int r = 0; r < 2 * 640; ++r)
        for (int i = 0; i < nb; ++i) {
            const uint16_t d = rand_half(rng);
            std::memcpy(&blob[(size_t) r * f.gu_row + (size_t) i * bb], &d, 2);
        }
    Acts a;
    make_acts(a, 6, 2560, rng, 0);
    std::vector<float> x(2560);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<std::vector<uint8_t>> act(6, std::vector<uint8_t>(f.act_bytes + 64));
    const void* ap[6];
    for (int t = 0; t < 6; ++t) {
        for (auto& v : x) v = nd(rng);
        cpu::native_quant_act(f, x.data(), act[(size_t) t].data());
        ap[t] = act[(size_t) t].data();
    }
    uint64_t h = 1469598103934665603ull;
    const cpu::Iq3sMrCounters c0 = cpu::iq3s_mr_counters();
    for (int nt = 1; nt <= 6; ++nt)
        for (const auto& rg : {std::pair<int, int>{0, 640}, std::pair<int, int>{5, 133}, std::pair<int, int>{639, 640}}) {
            Out o(nt, 640);
            cpu::native_gu_rows(f, blob.data(), ap, nt, o.ptr, rg.first, rg.second);
            for (int t = 0; t < nt; ++t)
                for (int r = rg.first; r < rg.second; ++r) {
                    uint32_t u;
                    std::memcpy(&u, &o.ptr[t][r], 4);
                    h = (h ^ u) * 1099511628211ull;
                }
        }
    const cpu::Iq3sMrCounters c1 = cpu::iq3s_mr_counters();
    std::printf("dispatch gu_type %d: output hash %016llx" "%s" "mode %d, kernel calls by token count:", gu_type, (unsigned long long) h, "  ", cpu::iq3s_mr_mode());
    for (int t = 1; t <= 6; ++t) std::printf(" %d:%llu", t, (unsigned long long) (c1.calls[t] - c0.calls[t]));
    std::printf(" (ggml-order calls %llu, u8 calls %llu)\n", (unsigned long long) (c1.ggml_calls - c0.ggml_calls), (unsigned long long) (c1.u8_calls - c0.u8_calls));
    char line[512];
    if (cpu::iq3s_mr_line(line, sizeof line, c0) > 0) std::printf("%s\n", line);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (!cpu::cpu_avx2_ok()) {
        std::printf("iq3s_mr_parity: no AVX2 on this CPU, skipped\n");
        return 77;
    }
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--bench") return run_bench(argc, argv);
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--dispatch") return run_dispatch(i + 1 < argc ? std::atoi(argv[i + 1]) : 21);
    return run_parity();
}
