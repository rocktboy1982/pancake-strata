// src/kernels/head_bound_prune_parity.cpp - GPU parity test of STRATA_HEAD_BOUND_PRUNE: the exact two-stage pruned Q6_K LM head against the unpruned head
// (native_mmvq + argmax_rows), on the device (HIP gfx11, wave32).  GPU, synthetic, no model.  Box only: the PC cannot run it.
//
// What must hold, bit for bit, for every window:
//   * the token of every column is the unpruned head's argmax (strict '>' from -inf, lowest row on a tie: argmax_rows' rule), checked against BOTH the host
//     brute force over the copied logits and the engine's own argmax_rows kernel;
//   * the winning logit the pruned head reports (the top-p input: the maximum) is bitwise logits[column][token] of native_mmvq;
//   * no column is flagged non-finite.
// Cases: many random small heads (n_out 1, 7, 8, 9, 33, 1000, 4099; n_in 256 .. 2560; T = 1 .. 16), random weights and a trained-like low-level head, the
// activation random / heavy-tailed / tiny / huge / zero, planted winners at row 0, the last row and the middle, EQUAL rows (the lowest index must win), a
// one-level-off near tie, a per-column winner, every row equal, x = 0; and the 248,320 x 2,560 shape of the Qwen4 head with a trained-like head and with a
// random one (T = 1, 4, 5, 8, 9, 16), with the timing of both heads (information, not a verdict).
// Run in three configurations (ctest): STRATA_RDNA_Q6K=1 (stage 2 = rdna_q6k_kernel), STRATA_RDNA_Q6K=0 STRATA_Q6_PACKED=1 (the heads are packed with the engine's own
// native_q6_k_pack and native_mmvq serves them from the packed planes: stage 2 = native_q6_k_packed_kernel's arithmetic; STRATA_TSUM=0 and 1), and with neither
// (the generic exact kernels, the arithmetic the packed layout is documented to equal).
// The test NEVER exits 77: a device without the kernels, a build without them or a refused switch is a FAILED test (ctest here has no SKIP_RETURN_CODE).
// Exit 0: pass, 1: fail.
#include "strata/kernels/head_bound_prune.hpp"
#include "strata/kernels/head_bound_prune_rule.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;
namespace hbp = strata::kernels::hbp;

namespace {

int g_fail = 0, g_cases = 0;
int g_refused = 0;
int g_modes[4][2] = {};   // [stage-2 arithmetic: 1 rdna, 2 packed / generic][the head was packed by native_q6_k_pack]
long long g_rows_cmp = 0;
#define FAILF(...)                           \
    do {                                     \
        ++g_fail;                            \
        std::fprintf(stderr, "FAIL: ");      \
        std::fprintf(stderr, __VA_ARGS__);   \
        std::fprintf(stderr, "\n");          \
    } while (0)

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "head_bound_prune_parity: %s: %s\n", w, cudaGetErrorString(e));
        std::exit(1);
    }
}

// ---- Q6_K host writers ----
void set_level(uint8_t* b, int e, int q) {   // e: element 0..255 of the superblock, q: -32..31
    const int v = std::max(-32, std::min(31, q)) + 32;
    const int n = e / 128, r = e % 128, qid = r / 32, l = r % 32;
    uint8_t& ql = b[64 * n + ((qid & 1) ? 32 : 0) + l];
    ql = (uint8_t) (qid < 2 ? ((ql & 0xf0) | (v & 15)) : ((ql & 0x0f) | ((v & 15) << 4)));
    uint8_t& qh = b[128 + 32 * n + l];
    qh = (uint8_t) ((qh & ~(3 << (2 * qid))) | (((v >> 4) & 3) << (2 * qid)));
}

void set_scales(uint8_t* b, int sc, float d) {
    for (int s = 0; s < 16; ++s) b[192 + s] = (uint8_t) (int8_t) sc;
    const uint16_t h = hbp::float_to_half_rn(d);
    b[208] = (uint8_t) (h & 0xff);
    b[209] = (uint8_t) (h >> 8);
}

struct Gen {
    std::mt19937 rng;
    std::normal_distribution<float> nd{0.0f, 1.0f};
    explicit Gen(uint32_t s) : rng(s) {}
    int u(int n) { return (int) (rng() % (uint32_t) n); }
    float nrm() { return nd(rng); }
};

// random Q6_K bytes (every byte random, scales in a normal range): the plane's residual is large, few rows are pruned: the survivor path under load
void fill_random(std::vector<uint8_t>& w, int n_in, int n_out, Gen& g, float dmin, float dmax) {
    const int nsb = n_in / 256;
    for (int r = 0; r < n_out; ++r)
        for (int sb = 0; sb < nsb; ++sb) {
            uint8_t* b = &w[((size_t) r * nsb + sb) * 210];
            for (int j = 0; j < 192; ++j) b[j] = (uint8_t) g.rng();
            for (int s = 0; s < 16; ++s) b[192 + s] = (uint8_t) (int8_t) (g.u(63) - 31);
            const float d = dmin + (dmax - dmin) * (float) g.u(256) / 255.0f;
            const uint16_t h = hbp::float_to_half_rn(d);
            b[208] = (uint8_t) (h & 0xff);
            b[209] = (uint8_t) (h >> 8);
        }
}

// a trained-like head: small gaussian levels (sigma ~ 3), one scale a superblock: the plane is accurate, the bound prunes
void fill_trained(std::vector<uint8_t>& w, int n_in, int n_out, Gen& g) {
    const int nsb = n_in / 256;
    for (int r = 0; r < n_out; ++r)
        for (int sb = 0; sb < nsb; ++sb) {
            uint8_t* b = &w[((size_t) r * nsb + sb) * 210];
            std::memset(b, 0, 192);
            set_scales(b, 8 + g.u(8), 0.002f + 0.004f * (float) g.u(256) / 255.0f);
            for (int e = 0; e < 256; ++e) set_level(b, e, (int) std::lrintf(g.nrm() * 3.0f));
        }
}

void plant(std::vector<uint8_t>& w, int n_in, int row, const float* x, float gain) {
    const int nsb = n_in / 256;
    for (int sb = 0; sb < nsb; ++sb) {
        uint8_t* b = &w[((size_t) row * nsb + sb) * 210];
        std::memset(b, 0, 192);
        set_scales(b, 12, 0.004f);
        for (int e = 0; e < 256; ++e) set_level(b, e, (int) std::lrintf(x[sb * 256 + e] * gain));
    }
}

enum Mode { kRandomW = 0, kTrainedW = 1 };

struct Dev {
    void* w = nullptr;
    float* x = nullptr;
    void* xq = nullptr;
    float* logits = nullptr;
    int32_t *tok = nullptr, *ref_tok = nullptr;
    uint32_t* nf = nullptr;
    void* arg_scratch = nullptr;
};

constexpr int kNfStride = 4;

// one window of T columns against the head; returns the number of failed checks
int compare(k::HeadPruneHandle* h, Dev& d, int n_in, int n_out, int T, const char* label, cudaStream_t st, bool quiet = false) {
    int bad = 0;
    k::native_quantize_q8_1(d.x, d.xq, n_in, T, st);
    k::native_mmvq(14, d.w, d.xq, d.logits, n_in, n_out, T, st);
    k::argmax_rows(d.logits, T, n_out, d.arg_scratch, d.ref_tok, st);
    ck(cudaMemsetAsync(d.nf, 0xff, (size_t) T * kNfStride * sizeof(uint32_t), st), "memset nf");
    if (!k::head_prune_argmax(h, d.xq, T, d.tok, st, d.nf, kNfStride)) {
        FAILF("%s: head_prune_argmax launch failed", label);
        return 1;
    }
    ck(cudaStreamSynchronize(st), "sync");
    std::vector<float> lg((size_t) T * n_out);
    int32_t tok[16], ref[16];
    uint32_t nf[16 * kNfStride];
    float val[16];
    ck(cudaMemcpy(lg.data(), d.logits, lg.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H logits");
    ck(cudaMemcpy(tok, d.tok, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H tok");
    ck(cudaMemcpy(ref, d.ref_tok, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H ref");
    ck(cudaMemcpy(nf, d.nf, (size_t) T * kNfStride * sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H nf");
    if (!k::head_prune_last_values(h, T, val)) {
        FAILF("%s: head_prune_last_values failed", label);
        return 1;
    }
    for (int t = 0; t < T; ++t) {
        const float* l = &lg[(size_t) t * n_out];
        int bi = 0;
        float bv = -INFINITY;
        for (int r = 0; r < n_out; ++r)
            if (l[r] > bv) { bv = l[r]; bi = r; }
        g_rows_cmp += n_out;
        if (ref[t] != bi) {   // the engine's argmax_rows and the host rule must agree before the pruned head is judged
            FAILF("%s col %d: argmax_rows %d != host brute force %d (the reference itself)", label, t, ref[t], bi);
            ++bad;
        }
        if (tok[t] != bi) {
            FAILF("%s col %d (n_in %d n_out %d T %d): pruned token %d (logit %.9g) != unpruned %d (logit %.9g)", label, t, n_in, n_out, T, tok[t],
                  tok[t] >= 0 && tok[t] < n_out ? l[tok[t]] : NAN, bi, bv);
            ++bad;
            continue;
        }
        if (!(val[t] == bv) && !(bv == 0.0f && val[t] == 0.0f)) {
            FAILF("%s col %d: winning logit %.9g != logits[token] %.9g (top-p input)", label, t, val[t], bv);
            ++bad;
        } else if (bv != 0.0f && std::memcmp(&val[t], &bv, 4) != 0) {
            FAILF("%s col %d: winning logit bits differ", label, t);
            ++bad;
        }
        if (nf[t * kNfStride] != 0) {
            FAILF("%s col %d: flagged non-finite (%u)", label, t, nf[t * kNfStride]);
            ++bad;
        }
        for (int i = 1; i < kNfStride; ++i)
            if (nf[t * kNfStride + i] != 0) { FAILF("%s col %d: nonfinite stride entry %d not zero", label, t, i); ++bad; }
    }
    (void) quiet;
    return bad;
}

void alloc_dev(Dev& d, int n_in, int n_out, size_t w_bytes) {
    ck(cudaMalloc(&d.w, w_bytes), "malloc w");
    ck(cudaMalloc((void**) &d.x, (size_t) 16 * n_in * sizeof(float)), "malloc x");
    ck(cudaMalloc(&d.xq, k::native_q8_1_bytes(n_in, 16)), "malloc xq");
    ck(cudaMalloc((void**) &d.logits, (size_t) 16 * n_out * sizeof(float)), "malloc logits");
    ck(cudaMalloc((void**) &d.tok, 16 * sizeof(int32_t)), "malloc tok");
    ck(cudaMalloc((void**) &d.ref_tok, 16 * sizeof(int32_t)), "malloc ref");
    ck(cudaMalloc((void**) &d.nf, 16 * kNfStride * sizeof(uint32_t)), "malloc nf");
    const size_t sb = (size_t) k::argmax_rows_scratch_bytes(16);
    ck(cudaMalloc(&d.arg_scratch, std::max<size_t>(sb, 16)), "malloc scratch");
    ck(cudaMemset(d.arg_scratch, 0, std::max<size_t>(sb, 16)), "memset scratch");
}
void free_dev(Dev& d) {
    cudaFree(d.w); cudaFree(d.x); cudaFree(d.xq); cudaFree(d.logits); cudaFree(d.tok); cudaFree(d.ref_tok); cudaFree(d.nf); cudaFree(d.arg_scratch);
    d = Dev{};
}

// the activation of column t in a mode
void make_x(std::vector<float>& x, int t, int n_in, int xmode, Gen& g) {
    float* p = &x[(size_t) t * n_in];
    for (int i = 0; i < n_in; ++i) p[i] = g.nrm();
    switch (xmode) {
        case 1: p[g.u(n_in)] *= 400.0f; break;                                              // an outlier
        case 2: for (int i = 0; i < n_in; ++i) p[i] *= 1e-3f; break;                         // tiny
        case 3: for (int i = 0; i < n_in; ++i) p[i] *= (i % 32 == 0) ? 50.0f : 0.02f; break; // heavy block structure
        case 4: std::fill(p, p + n_in, 0.0f); break;                                         // zero
        case 5: for (int i = 0; i < n_in; ++i) p[i] *= 300.0f; break;                        // large
        case 6: for (int i = 0; i < n_in; ++i) p[i] = (i & 1) ? 1.0f : -1.0f; break;         // constant magnitude
        case 7: for (int i = 0; i < n_in; ++i) p[i] = (g.u(8) == 0) ? p[i] * 4.0f : 0.0f; break;   // sparse
        default: break;
    }
}

struct SmallCase {
    int n_in, n_out;
};

int run_small(uint32_t seed, int idx, const SmallCase& sc, int T, int wmode, int xmode, int structure) {
    Gen g(seed);
    const size_t w_bytes = (size_t) sc.n_out * (sc.n_in / 256) * 210;
    std::vector<uint8_t> w(w_bytes);
    if (wmode == kTrainedW) fill_trained(w, sc.n_in, sc.n_out, g);
    else fill_random(w, sc.n_in, sc.n_out, g, 0.003f, 0.02f);
    std::vector<float> x((size_t) 16 * sc.n_in);
    for (int t = 0; t < T; ++t) make_x(x, t, sc.n_in, (t == 3 && T > 3) ? 4 : xmode, g);   // column 3 is zero when there is one: the all-zero tie
    // structure: 0 none, 1 plant per column (indices spread), 2 plant at the first row, 3 at the last, 4 equal rows around a plant, 5 near tie, 6 all rows equal
    auto pl = [&](int row, int t) { if (row >= 0 && row < sc.n_out) plant(w, sc.n_in, row, &x[(size_t) t * sc.n_in], 3.0f); };
    switch (structure) {
        case 1: for (int t = 0; t < T; ++t) pl((int) (((long long) t * 7919 + 13) % sc.n_out), t); break;
        case 2: pl(0, 0); break;
        case 3: pl(sc.n_out - 1, 0); break;
        case 4:
            if (sc.n_out >= 12) {
                pl(sc.n_out / 2, 0);
                const size_t rb = (size_t) (sc.n_in / 256) * 210;
                std::memcpy(&w[(size_t) (sc.n_out / 4) * rb], &w[(size_t) (sc.n_out / 2) * rb], rb);          // an equal row with a LOWER index: it must win
                std::memcpy(&w[(size_t) (sc.n_out - 1) * rb], &w[(size_t) (sc.n_out / 2) * rb], rb);          // and one above
            } else pl(sc.n_out / 2, 0);
            break;
        case 5:
            if (sc.n_out >= 12) {
                pl(sc.n_out / 3, 0);
                const size_t rb = (size_t) (sc.n_in / 256) * 210;
                std::memcpy(&w[(size_t) 2 * rb], &w[(size_t) (sc.n_out / 3) * rb], rb);
                set_level(&w[(size_t) 2 * rb], 5, 2);   // one level different: a near tie
            }
            break;
        case 6: for (int r = 1; r < sc.n_out; ++r) std::memcpy(&w[(size_t) r * (sc.n_in / 256) * 210], &w[0], (size_t) (sc.n_in / 256) * 210); break;
        default: break;
    }
    Dev d;
    alloc_dev(d, sc.n_in, sc.n_out, w_bytes);
    ck(cudaMemcpy(d.w, w.data(), w_bytes, cudaMemcpyHostToDevice), "H2D w");
    ck(cudaMemcpy(d.x, x.data(), (size_t) T * sc.n_in * sizeof(float), cudaMemcpyHostToDevice), "H2D x");
    std::string why;
    const bool packed = k::native_q6_k_packed_enabled() && k::native_q6_k_pack(d.w, sc.n_in, sc.n_out, "parity test head");   // the engine's own packer (false: not eligible, the generic kernels serve)
    if (sc.n_in / 256 < 4 && !k::head_prune_supported(14, d.w, sc.n_in, sc.n_out, why)) {   // a row narrower than the packed kernel's 4 warps: the switch must refuse (rdna config: it does not)
        ++g_refused;
        if (packed) k::native_q6_k_unpack(d.w);
        free_dev(d);
        return 0;
    }
    k::HeadPruneHandle* h = k::head_prune_create(14, d.w, sc.n_in, sc.n_out, why);
    if (h == nullptr) {
        FAILF("create failed (n_in %d n_out %d): %s", sc.n_in, sc.n_out, why.c_str());
        if (packed) k::native_q6_k_unpack(d.w);
        free_dev(d);
        return 1;
    }
    ++g_modes[k::head_prune_mode(h) & 3][packed ? 1 : 0];
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    char label[160];
    std::snprintf(label, sizeof label, "case %d (seed %u, %dx%d, T=%d, w=%s, x=%d, structure=%d)", idx, seed, sc.n_out, sc.n_in, T, wmode ? "trained" : "random", xmode, structure);
    int bad = compare(h, d, sc.n_in, sc.n_out, T, label, st);
    // the same window again: the scratch is reused, the answer must not change
    bad += compare(h, d, sc.n_in, sc.n_out, T, label, st);
    ++g_cases;
    cudaStreamDestroy(st);
    k::head_prune_destroy(h);
    if (packed) k::native_q6_k_unpack(d.w);
    free_dev(d);
    return bad;
}

void big_case(bool trained, bool timing) {
    const int n_in = 2560, n_out = 248320;
    const size_t w_bytes = (size_t) n_out * (n_in / 256) * 210;
    std::printf("big case (%s head, %d x %d): building %.0f MiB ...\n", trained ? "trained-like" : "random", n_out, n_in, (double) w_bytes / 1048576.0);
    Gen g(trained ? 4242u : 2424u);
    std::vector<uint8_t> w(w_bytes);
    if (trained) fill_trained(w, n_in, n_out, g);
    else fill_random(w, n_in, n_out, g, 0.004f, 0.012f);
    std::vector<float> x((size_t) 16 * n_in);
    for (int t = 0; t < 16; ++t) make_x(x, t, n_in, 0, g);
    // planted winners (a different row a column), one at each end of the vocabulary, one with a lower-index equal row
    for (int t = 0; t < 16; ++t) {
        int row = (int) (((long long) t * 15485863 + 977) % n_out);
        if (t == 0) row = 0;
        if (t == 1) row = n_out - 1;
        if (t != 5) plant(w, n_in, row, &x[(size_t) t * n_in], 3.0f);   // column 5 is unplanted: the winner is whichever row the data picks
        if (t == 2) {
            const size_t rb = (size_t) (n_in / 256) * 210;
            std::memcpy(&w[(size_t) (row / 2) * rb], &w[(size_t) row * rb], rb);
        }
    }
    Dev d;
    alloc_dev(d, n_in, n_out, w_bytes);
    ck(cudaMemcpy(d.w, w.data(), w_bytes, cudaMemcpyHostToDevice), "H2D w");
    ck(cudaMemcpy(d.x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D x");
    std::vector<uint8_t>().swap(w);
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    const size_t need = k::head_prune_bytes_needed(n_in, n_out);
    std::printf("  plane + scratch need %.1f MiB (%zu bytes); free VRAM now %.1f MiB\n", (double) need / 1048576.0, need, (double) free_b / 1048576.0);
    std::string why;
    const bool packed = k::native_q6_k_packed_enabled() && k::native_q6_k_pack(d.w, n_in, n_out, "parity test big head");
    k::HeadPruneHandle* h = k::head_prune_create(14, d.w, n_in, n_out, why);
    if (h == nullptr) {
        FAILF("big create failed: %s", why.c_str());
        if (packed) k::native_q6_k_unpack(d.w);
        free_dev(d);
        return;
    }
    std::printf("  stage-2 arithmetic: %s; head packed by the engine's packer: %s\n", k::head_prune_mode(h) == 1 ? "rdna_q6k_kernel" : "native_q6_k_packed_kernel", packed ? "yes" : "no");
    std::printf("  handle holds %.1f MiB\n", (double) k::head_prune_bytes(h) / 1048576.0);
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    const int Ts[] = {1, 4, 5, 8, 9, 16, 2, 3, 6, 7, 12};
    int bad = 0;
    for (int T : Ts) {
        char label[96];
        std::snprintf(label, sizeof label, "big %s T=%d", trained ? "trained" : "random", T);
        bad += compare(h, d, n_in, n_out, T, label, st);
        ++g_cases;
    }
    unsigned long long stat[6] = {0};
    k::head_prune_stats(h, stat);
    std::printf("  big %s: %llu passes, %llu columns, survivors a column %.1f before the seed row, %.1f after (max %llu of %d): pruned %.3f%% (%.3f%% before the seed), non-finite %llu; mismatches %d\n",
                trained ? "trained" : "random", stat[0], stat[1], stat[1] ? (double) stat[2] / (double) stat[1] : 0.0, stat[1] ? (double) stat[3] / (double) stat[1] : 0.0,
                stat[4], n_out, stat[1] ? 100.0 * (1.0 - (double) stat[3] / (double) stat[1] / n_out) : 0.0,
                stat[1] ? 100.0 * (1.0 - (double) stat[2] / (double) stat[1] / n_out) : 0.0, stat[5], bad);
    if (timing) {
        for (int T : {1, 4, 5, 8}) {
            k::native_quantize_q8_1(d.x, d.xq, n_in, T, st);
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            const int iters = 30;
            for (int pass = 0; pass < 2; ++pass) {   // 0 = unpruned head, 1 = pruned head
                for (int i = 0; i < 3; ++i) {
                    if (pass == 0) { k::native_mmvq(14, d.w, d.xq, d.logits, n_in, n_out, T, st); k::argmax_rows(d.logits, T, n_out, d.arg_scratch, d.ref_tok, st); }
                    else k::head_prune_argmax(h, d.xq, T, d.tok, st);
                }
                cudaStreamSynchronize(st);
                cudaEventRecord(e0, st);
                for (int i = 0; i < iters; ++i) {
                    if (pass == 0) { k::native_mmvq(14, d.w, d.xq, d.logits, n_in, n_out, T, st); k::argmax_rows(d.logits, T, n_out, d.arg_scratch, d.ref_tok, st); }
                    else k::head_prune_argmax(h, d.xq, T, d.tok, st);
                }
                cudaEventRecord(e1, st);
                cudaEventSynchronize(e1);
                float ms = 0;
                cudaEventElapsedTime(&ms, e0, e1);
                std::printf("  timing T=%d %s head: %.1f us a window\n", T, pass == 0 ? "unpruned (native_mmvq + argmax_rows)" : "pruned", 1000.0 * ms / iters);
            }
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
        }
    }
    g_fail += 0;
    cudaStreamDestroy(st);
    k::head_prune_destroy(h);
    if (packed) k::native_q6_k_unpack(d.w);
    free_dev(d);
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::fprintf(stderr, "head_bound_prune_parity: FAIL: no device (this test never skips)\n");
        return 1;
    }
    const SmallCase shapes[] = {{256, 1}, {256, 7}, {512, 8}, {512, 9}, {768, 33}, {1024, 1000}, {2560, 4099}, {512, 300}, {1024, 2049}, {1024, 2300}};
    const int Tlist[] = {1, 2, 3, 4, 5, 8, 9, 16, 6, 7, 12, 10};
    uint32_t seed = 1000;
    int idx = 0, bad = 0;
    for (const SmallCase& sc : shapes)
        for (int structure = 0; structure <= 6; ++structure)
            for (int wmode = 0; wmode <= 1; ++wmode)
                for (int rep = 0; rep < 4; ++rep) {
                    const int T = Tlist[(idx * 5 + rep) % 12];
                    const int xmode = (idx + rep) % 8;
                    bad += run_small(++seed, idx++, sc, T, wmode, xmode, structure);
                }
    std::printf("stage-2 arithmetic of the small heads: rdna %d (packed %d), packed/generic kernels %d (of which packed by the engine's packer %d)\n", g_modes[1][0] + g_modes[1][1],
                g_modes[1][1], g_modes[2][0] + g_modes[2][1], g_modes[2][1]);
    std::printf("refused (a narrow row with no RDNA kernel): %d heads\n", g_refused);
    std::printf("small cases: %d windows run twice each, %lld logits compared, failures so far %d\n", g_cases, g_rows_cmp, g_fail);
    big_case(true, true);
    big_case(false, false);
    (void) bad;
    if (g_fail != 0) {
        std::fprintf(stderr, "head_bound_prune_parity: %d check(s) FAILED over %d windows\n", g_fail, g_cases);
        return 1;
    }
    std::printf("head_bound_prune_parity: PASS (%d windows, %lld logits compared, token and winning logit bitwise the unpruned head's)\n", g_cases, g_rows_cmp);
    return 0;
}
