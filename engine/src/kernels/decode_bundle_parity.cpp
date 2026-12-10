// src/kernels/decode_bundle_parity.cpp - the small exact decode / verify switches of LEADS.md Part A ("small exact bundle"),
// each A/B against its own default path in ONE run, BITWISE (the switch is forced through its test override, so the check does
// not depend on the process environment and the reference is never the changed path):
//   STRATA_ROWS_LOADS_FIRST  copy_rows_from_mapped / copy_rows_from_mapped_after: loads-first copy vs the one-read-one-store loop
//   STRATA_SAMPLER_X8        sample_tokens greedy (with penalties and a logit bias) and the one-block sampled path (STRATA_SAMPLER_ONE_BLOCK=1,
//                            set below before the first call), argmax_rows, argmax_rows_val_idx, row_top_prob_split: eight logit loads in flight
//   STRATA_MMVF_ROWS1        bf16_gemv_fp32_mmvf: the one-token call on the 4-rows-per-block kernel vs the one-row-per-block kernel
// Inputs include ties at the maximum, NaN, -inf, denormals; row widths and vocabularies that are not a multiple of the unrolled group.
// Exit 77 (skip): no device or a build without these kernels.  GPU, synthetic, no model.  The exact classes are argued in the commit
// that adds this file (E0: the same values in the same places, the same picks, the same per-output FMA / reduction order).
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#if defined(_WIN32)
#define setenv(k, v, o) _putenv_s((k), (v))
#endif

namespace strata::kernels {   // the test overrides (elementwise.cu, sampler.cu, verify_kernels.cu, native_bf16.cu), declared there, not in a header
void rows_loads_first_test_override(int mode);
void sampler_x8_test_override(int mode);
void verify_x8_test_override(int mode);
void mmvf_rows1_test_override(int mode);
}  // namespace strata::kernels

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
template <class T> T* dev(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
    return p;
}
template <class T> void up(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "h2d"); }
template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
    return h;
}
template <class T> bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}
int g_bad = 0, g_cases = 0;
void report(bool ok, const char* what, int a, int b) {
    ++g_cases;
    if (!ok) { ++g_bad; std::printf("FAIL %s (%d, %d)\n", what, a, b); }
}

// ---- STRATA_ROWS_LOADS_FIRST
void test_rows_loads_first(cudaStream_t st) {
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> ud(-1e3f, 1e3f);
    for (const int64_t width : {4, 12, 516, 2560, 4096, 4100, 5124, 8200, 12292}) {
        for (const int64_t rows : {1, 3, 17}) {
            std::vector<float> h((size_t) rows * width);
            for (float& v : h) v = ud(rng);
            h[0] = -0.0f;
            if (h.size() > 3) h[3] = std::numeric_limits<float>::quiet_NaN();
            float* src = dev<float>(h.size());
            up(src, h);
            std::vector<int32_t> hit = {rows > 1 ? 1 : 0, rows > 2 ? 2 : 0};
            int32_t* dhit = dev<int32_t>(2);
            int32_t* dcnt = dev<int32_t>(1);
            up(dhit, hit);
            const std::vector<int32_t> cnt = {rows > 2 ? 2 : 1};
            up(dcnt, cnt);
            uint32_t* flag = dev<uint32_t>(1);
            const std::vector<uint32_t> fv = {7u};
            up(flag, fv);
            float* out[2][2];
            for (int m = 0; m < 2; ++m)
                for (int a = 0; a < 2; ++a) {
                    out[m][a] = dev<float>(h.size());
                    ck(cudaMemset(out[m][a], 0xAB, h.size() * 4), "memset");
                    k::rows_loads_first_test_override(m);
                    if (a == 0) k::copy_rows_from_mapped(out[m][a], src, rows, width, dhit, dcnt, st);
                    else k::copy_rows_from_mapped_after(flag, 7u, out[m][a], src, rows, width, dhit, dcnt, st);
                    ck(cudaStreamSynchronize(st), "sync");
                }
            k::rows_loads_first_test_override(-1);
            for (int a = 0; a < 2; ++a)
                report(same(down(out[0][a], h.size()), down(out[1][a], h.size())), a ? "copy_rows_from_mapped_after loads-first" : "copy_rows_from_mapped loads-first",
                       (int) width, (int) rows);
            for (int m = 0; m < 2; ++m) for (int a = 0; a < 2; ++a) cudaFree(out[m][a]);
            cudaFree(src); cudaFree(dhit); cudaFree(dcnt); cudaFree(flag);
        }
    }
}

// ---- STRATA_SAMPLER_X8
std::vector<float> logits_row_set(std::mt19937& rng, int rows, int n) {
    std::normal_distribution<float> nd(0.0f, 4.0f);
    std::vector<float> h((size_t) rows * n);
    for (float& v : h) v = nd(rng);
    for (int r = 0; r < rows; ++r) {   // ties at the maximum, NaN, -inf, denormals
        float* p = h.data() + (size_t) r * n;
        const float top = 50.0f + (float) r;
        if (n > 40) { p[n / 3] = top; p[n - 2] = top; p[7] = top; }            // the lowest index wins
        if (n > 20) { p[5] = std::numeric_limits<float>::quiet_NaN(); p[11] = -std::numeric_limits<float>::infinity(); p[13] = 1e-40f; }
        if (r == rows - 1 && rows > 1) for (int i = 0; i < n; ++i) p[i] = -std::numeric_limits<float>::infinity();   // no value above -inf
    }
    return h;
}
void test_sampler_x8(cudaStream_t st) {
    std::mt19937 rng(23);
    for (const int n : {248320, 33, 1025, 8192 + 5, 40525}) {
        for (const int rows : {1, 4}) {
            std::vector<float> h = logits_row_set(rng, rows, n);
            float* d = dev<float>(h.size());
            up(d, h);
            std::vector<int> hist((size_t) rows * 16, -1);
            for (int r = 0; r < rows; ++r) for (int i = 0; i < 12; ++i) hist[(size_t) r * 16 + i] = (int) (rng() % (unsigned) n);
            int* dh = dev<int>(hist.size());
            up(dh, hist);
            std::vector<float> bias((size_t) n, 0.0f);
            for (int i = 0; i < n; i += 97) bias[i] = ((i / 97) & 1) ? 0.75f : -0.5f;
            float* db = dev<float>(bias.size());
            up(db, bias);
            int* dout = dev<int>(rows);
            for (const int variant : {0, 1, 2, 3, 4}) {   // greedy plain / penalties / bias / both ; sampled one-block with penalties + bias
                k::SamplerParams p;
                p.greedy = variant < 4;
                p.temperature = variant < 4 ? 0.0f : 0.8f;
                p.top_k = 20; p.top_p = 0.95f; p.seed = 99; p.counter = 5;
                const bool pen = variant == 1 || variant == 3 || variant == 4;
                if (pen) { p.penalty_last_n = 12; p.penalty_repeat = 1.1f; p.penalty_freq = 0.2f; p.penalty_present = 0.1f; }
                if (variant == 2 || variant == 3 || variant == 4) p.logit_bias = db;
                std::vector<int> res[2];
                for (int m = 0; m < 2; ++m) {
                    k::sampler_x8_test_override(m);
                    ck(cudaMemset(dout, 0xff, (size_t) rows * 4), "memset");
                    k::sample_tokens(d, rows, n, pen ? dh : nullptr, pen ? 16 : 0, p, dout, st);
                    ck(cudaStreamSynchronize(st), "sync");
                    res[m] = down(dout, rows);
                }
                k::sampler_x8_test_override(-1);
                report(same(res[0], res[1]), variant < 4 ? "sample_tokens greedy X8" : "sample_tokens one-block X8", n, variant * 100 + rows);
            }
            // argmax_rows / argmax_rows_val_idx / row_top_prob_split (the multi-block head ops)
            uint8_t* sa = dev<uint8_t>(k::argmax_rows_scratch_bytes(8));
            uint8_t* stp = dev<uint8_t>(k::row_top_prob_scratch_bytes(8));
            ck(cudaMemset(sa, 0, k::argmax_rows_scratch_bytes(8)), "memset");
            ck(cudaMemset(stp, 0, k::row_top_prob_scratch_bytes(8)), "memset");
            int32_t* ids = dev<int32_t>(rows);
            float* pv = dev<float>(rows);
            float* pp = dev<float>(rows);
            int32_t* oi = dev<int32_t>(rows);
            std::vector<int32_t> hid(rows);
            for (int r = 0; r < rows; ++r) hid[r] = (int32_t) (rng() % (unsigned) std::min(n, 20));
            up(ids, hid);
            std::vector<int32_t> a[2], b[2];
            std::vector<float> v[2], pr[2];
            for (int m = 0; m < 2; ++m) {
                k::verify_x8_test_override(m);
                k::argmax_rows(d, rows, n, sa, oi, st);
                ck(cudaStreamSynchronize(st), "sync");
                a[m] = down(oi, rows);
                k::argmax_rows_val_idx(d, rows, n, 3, sa, pv, oi, st);
                ck(cudaStreamSynchronize(st), "sync");
                b[m] = down(oi, rows);
                v[m] = down(pv, rows);
                k::row_top_prob_split(d, rows, n, ids, pp, stp, st);
                ck(cudaStreamSynchronize(st), "sync");
                pr[m] = down(pp, rows);
            }
            k::verify_x8_test_override(-1);
            report(same(a[0], a[1]), "argmax_rows X8", n, rows);
            report(same(b[0], b[1]) && same(v[0], v[1]), "argmax_rows_val_idx X8", n, rows);
            report(same(pr[0], pr[1]), "row_top_prob_split X8", n, rows);
            cudaFree(sa); cudaFree(stp); cudaFree(ids); cudaFree(pv); cudaFree(pp); cudaFree(oi);
            cudaFree(d); cudaFree(dh); cudaFree(db); cudaFree(dout);
        }
    }
}

// ---- STRATA_MMVF_ROWS1
void test_mmvf_rows1(cudaStream_t st) {
    std::mt19937 rng(31);
    std::uniform_real_distribution<float> ud(-1.f, 1.f);
    struct Sh { int ni, no; };
    for (const Sh sh : {Sh{2560, 512}, Sh{2048, 256}, Sh{2560, 64}, Sh{2560, 63}, Sh{192, 65}, Sh{64, 130}, Sh{4096, 1000}, Sh{3000, 129}, Sh{8192, 100}, Sh{512, 257}, Sh{1024, 7}}) {
        std::vector<float> hx(sh.ni);
        std::vector<uint16_t> hw((size_t) sh.no * sh.ni);
        for (float& v : hx) v = ud(rng);
        for (auto& v : hw) { float f = ud(rng); uint32_t bits; std::memcpy(&bits, &f, 4); v = (uint16_t) (bits >> 16); }
        float* x = dev<float>(hx.size());
        uint16_t* w = dev<uint16_t>(hw.size());
        float* y = dev<float>(sh.no);
        up(x, hx); up(w, hw);
        std::vector<float> res[2];
        for (int m = 0; m < 2; ++m) {
            k::mmvf_rows1_test_override(m);
            ck(cudaMemset(y, 0xff, (size_t) sh.no * 4), "memset");
            k::bf16_gemv_fp32_mmvf(x, w, y, sh.ni, sh.no, st);
            ck(cudaStreamSynchronize(st), "sync");
            res[m] = down(y, sh.no);
        }
        k::mmvf_rows1_test_override(-1);
        report(same(res[0], res[1]), "bf16_gemv_fp32_mmvf ROWS1", sh.ni, sh.no);
        cudaFree(x); cudaFree(w); cudaFree(y);
    }
}
}  // namespace

int main() {
    setenv("STRATA_SAMPLER_ONE_BLOCK", "1", 1);   // sample_tokens' sampled path: the one-block kernel (the split sampler has no X8 variant)
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) { std::printf("SKIP: no GPU\n"); return 77; }
#if !defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    std::printf("SKIP: HIP (not gfx906) build only\n");
    return 77;
#endif
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    test_rows_loads_first(st);
    test_sampler_x8(st);
    test_mmvf_rows1(st);
    std::printf("%s: %d of %d A/B cases bitwise equal to the default path (ROWS_LOADS_FIRST, SAMPLER_X8, MMVF_ROWS1)\n", g_bad ? "FAIL" : "PASS", g_cases - g_bad, g_cases);
    return g_bad ? 1 : 0;
}
