// src/kernels/qsa_skip_identity_parity.cpp - LEADS.md Part S row S10 (STRATA_QSA_SKIP_SHORT): the skip variant of the window graph
// leaves out the indexer block scores and top-k and lets the attention read the identity table (cell i = i, include/strata/core/
// qsa_skip_short.hpp).  That is exact only where the real top-k returns the identity: every row whose n_kv is within the bound
// (idx_top_k + idx_block - 1 = 2051).  This test (GPU, synthetic, no model) runs the engine top-k (qsa_block_topk, the reference
// kernel and the verifier long variant) over random, tied and equal scores for every n_kv 1..2051 (windows of 1, 3 and 8 rows ending
// at it) and compares the first `width` ids of every row with the identity table bit for bit; rows past the bound must NOT be the
// identity (the negative control: the skip would be wrong there, which is why the bound clamps the threshold).
//
// Usage: qsa_skip_identity_parity --selftest
#include "strata/core/qsa_skip_short.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}

enum Mode { kRandom, kTied, kEqual };
enum Kernel { kDispatch, kRef, kLong };

// A window of `nq` rows whose last row has n_kv = last; returns how many rows have the identity as their first `width` ids.
int64_t run_window(int64_t last, int64_t nq, Mode mode, Kernel kern, int64_t capacity, std::mt19937& rng) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t max_blocks = capacity / s.idx_block + 2, cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    std::vector<int32_t> steps((size_t) (nq * k::kStepCount));
    for (int64_t i = 0; i < nq; ++i) {
        int32_t* st = steps.data() + i * k::kStepCount;
        const int64_t pos = last - nq + i;   // n_kv = pos + 1
        st[k::kStepPos] = (int32_t) pos;
        st[k::kStepNKv] = (int32_t) (pos + 1);
        st[k::kStepNBid] = (int32_t) ((pos + 1) / s.idx_block);
        st[k::kStepWidth] = (int32_t) k::qsa_selection_width(pos + 1, s);
    }
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> scores((size_t) (nq * max_blocks));
    for (int64_t i = 0; i < nq; ++i) {
        const int32_t* st = steps.data() + i * k::kStepCount;
        float* row = scores.data() + i * max_blocks;
        for (int64_t b = 0; b < max_blocks; ++b) {
            float v = mode == kEqual ? 0.25f : nd(rng);
            if (mode == kTied) v = std::floor(v * 8.0f) / 8.0f;
            row[b] = v;
        }
        if (st[k::kStepNKv] % s.idx_block != 0) row[st[k::kStepNBid]] += 1e9f;   // the tail block, as the scorers leave it
    }
    int32_t *d_steps = nullptr, *d_ids = nullptr, *d_scratch = nullptr;
    float* d_scores = nullptr;
    ck(cudaMalloc(&d_steps, steps.size() * 4), "malloc");
    ck(cudaMalloc(&d_scores, scores.size() * 4), "malloc");
    ck(cudaMalloc(&d_ids, (size_t) (nq * cap) * 4), "malloc");
    const int64_t scr = k::qsa_topk_multi_scratch_ints(nq);
    if (scr > 0) ck(cudaMalloc(&d_scratch, (size_t) scr * 4), "malloc");
    ck(cudaMemcpy(d_steps, steps.data(), steps.size() * 4, cudaMemcpyHostToDevice), "upload");
    ck(cudaMemcpy(d_scores, scores.data(), scores.size() * 4, cudaMemcpyHostToDevice), "upload");
    ck(cudaMemset(d_ids, 0xff, (size_t) (nq * cap) * 4), "memset");
    if (kern == kRef) k::qsa_block_topk_ref(d_scores, d_steps, nq, max_blocks, cap, s, d_ids, nullptr);
    else if (kern == kLong) k::qsa_block_topk_long(d_scores, d_steps, nq, max_blocks, cap, s, d_ids, nullptr, -1, d_scratch);
    else k::qsa_block_topk(d_scores, d_steps, nq, max_blocks, cap, s, d_ids, nullptr, -1);
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<int32_t> ids((size_t) (nq * cap)), ident((size_t) cap);
    ck(cudaMemcpy(ids.data(), d_ids, ids.size() * 4, cudaMemcpyDeviceToHost), "down");
    strata::core::qsa_identity_ids(ident.data(), cap);
    int64_t n = 0;
    for (int64_t i = 0; i < nq; ++i) {
        const int64_t w = steps[(size_t) (i * k::kStepCount + k::kStepWidth)];
        n += std::equal(ids.begin() + i * cap, ids.begin() + i * cap + w, ident.begin());
    }
    cudaFree(d_steps); cudaFree(d_scores); cudaFree(d_ids);
    if (d_scratch) cudaFree(d_scratch);
    return n;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2 || std::strcmp(argv[1], "--selftest") != 0) {
        std::fprintf(stderr, "usage: qsa_skip_identity_parity --selftest\n");
        return 2;
    }
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) { std::printf("qsa_skip_identity_parity: no GPU, skipped\n"); return 77; }
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t bound = k::qsa_selection_width(k::kTopkMaxCells, s);
    if (bound != strata::core::kQsaExactBound) {
        std::printf("FAIL: kQsaExactBound %lld != the shapes width %lld\n", (long long) strata::core::kQsaExactBound, (long long) bound);
        return 1;
    }
    std::mt19937 rng(12345);
    int64_t bad = 0, windows = 0, rows = 0;
    const char* kn[] = {"dispatch", "ref", "long"};
    for (int kern = 0; kern < 3; ++kern)
        for (int mode = 0; mode < 3; ++mode) {
            int64_t kbad = 0, krows = 0;
            for (int64_t last = 1; last <= bound; ++last) {
                if (kern != kDispatch && last % 7 != 0 && last < bound - 8) continue;   // the other kernels: a spread plus the bound edge
                const int64_t nqs[3] = {1, 3, 8};
                for (int64_t nq : nqs) {
                    if (nq > last) continue;
                    const int64_t got = run_window(last, nq, (Mode) mode, (Kernel) kern, (last + nq) % 2 ? 4096 : 262144, rng);
                    kbad += nq - got;
                    krows += nq;
                    ++windows;
                }
            }
            bad += kbad;
            rows += krows;
            std::printf("%s %s mode %d: %lld rows, %lld not the identity\n", kbad == 0 ? "PASS" : "FAIL", kn[kern], mode,
                        (long long) krows, (long long) kbad);
        }
    int64_t ctl_rows = 0, ctl_ident = 0;
    for (int64_t last : {bound + 1, bound + 2, bound + 5, (int64_t) 4096, (int64_t) 20000}) {
        ctl_rows += 1;
        ctl_ident += run_window(last, 1, kRandom, kDispatch, 32768, rng);
    }
    std::printf("%s negative control: %lld of %lld rows past the bound are the identity (must be 0)\n", ctl_ident == 0 ? "PASS" : "FAIL",
                (long long) ctl_ident, (long long) ctl_rows);
    const bool ok = bad == 0 && ctl_ident == 0;
    std::printf("qsa_skip_identity_parity: %s (%lld windows, %lld rows)\n", ok ? "PASS" : "FAIL", (long long) windows, (long long) rows);
    return ok ? 0 : 1;
}
