// src/kernels/rdna_q3k_exact_parity.cpp - the Q3_K wave32 decode GEMV variants of rdna_mmvq.cu against native_mmvq's generic kernel, BITWISE.
//
//     build/rdna_q3k_exact_parity        (ctest, STRATA_RDNA_Q6K=1; needs a gfx11 wave32 card; NEVER RUN on the PC: written for the box)
//
// What it asserts, for every shape x column count 1..16 (random weight blocks, normal activations, one shared Q8_1 quantization):
//   G  reference: native_mmvq with STRATA_RDNA_Q3K off (the generic four-warp kernels, multi_exact on, the RDNA wave kernel off)
//   E  mode exact, each of repack {0,1} x hoist {0,1}: output == G, every bit (the E0 claim of STRATA_RDNA_Q3K=exact; failing here means the
//      lane arithmetic or the lane-reduction order is not the generic one: nothing is exact then)
//   F  mode 1 (fast order) with repack / hoist: output == mode 1 alone, every bit (REPACK and HOIST change no arithmetic); and the control
//      "fast differs from G somewhere" over the whole run (else the exact check above would be vacuous for the order)
//   P  STRATA_RDNA_Q3K_FUSE: native_mmvq_pair(11, w1, w2) == the two single calls, bit for bit, in exact and in fast mode (n_out a multiple of 8)
// A repacked run registers a 112-byte decode copy (rdna_q3k_pack_host + rdna_q3k_register), as native_dense.cpp does at load.
// Exit 77 (skip): no device, wave64, or no RDNA kernels built.  Exit 1: any bit differs.  GPU, synthetic, no model.
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/gfx_arch.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#if defined(_WIN32)   // MSVC has no unsetenv
#define unsetenv(k) _putenv_s((k), "")
#endif

namespace strata::kernels {
bool rdna_q3k_enabled();
bool rdna_q6k_enabled();
void rdna_q3k_set_config(int mode, int repack, int hoist, int fuse);
}  // namespace strata::kernels

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}
struct Shape { int n_in, n_out; };
constexpr Shape kShapes[] = {{2560, 1000}, {4096, 256}, {256, 8}, {2048, 40}, {768, 24}, {5120, 64}};
constexpr int kMaxCols = 16;

struct Dev {
    void* w = nullptr;      // GGUF layout
    void* wp = nullptr;     // repacked copy
    size_t bytes = 0;
};
Dev upload(const std::vector<uint8_t>& w, int n_in, int n_out) {
    Dev d;
    d.bytes = w.size();
    ck(cudaMalloc(&d.w, w.size()), "malloc w");
    ck(cudaMemcpy(d.w, w.data(), w.size(), cudaMemcpyHostToDevice), "h2d w");
    const size_t pb = k::rdna_q3k_packed_bytes(n_in, n_out);
    std::vector<uint8_t> p(pb, 0xAA);
    k::rdna_q3k_pack_host(w.data(), p.data(), n_in, n_out);
    ck(cudaMalloc(&d.wp, pb), "malloc wp");
    ck(cudaMemcpy(d.wp, p.data(), pb, cudaMemcpyHostToDevice), "h2d wp");
    return d;
}
std::vector<uint32_t> run(const void* w, const void* dq, float* dy, int n_in, int n_out, int T, cudaStream_t st) {
    const size_t ny = (size_t) T * n_out;
    ck(cudaMemset(dy, 0xff, ny * 4), "memset y");   // NaN: a row never written fails
    k::native_mmvq(11, w, dq, dy, n_in, n_out, T, st);
    ck(cudaGetLastError(), "launch");
    ck(cudaStreamSynchronize(st), "sync");
    std::vector<uint32_t> o(ny);
    ck(cudaMemcpy(o.data(), dy, ny * 4, cudaMemcpyDeviceToHost), "d2h y");
    return o;
}
long long ndiff(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    long long n = a.size() != b.size() ? 1 << 30 : 0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) n += (a[i] != b[i]) || ((a[i] & 0x7f800000u) == 0x7f800000u);
    return n;
}
}  // namespace

int main() {
    unsetenv("STRATA_RDNA_KQ_ALL");
    unsetenv("STRATA_B6_MMVQ_ROWS");
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) { std::printf("SKIP: no GPU\n"); return 77; }
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "props");
    if (prop.warpSize != 32) { std::printf("SKIP: wave%d device\n", prop.warpSize); return 77; }
#if !defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    std::printf("SKIP: the RDNA GEMVs are not built here\n");
    return 77;
#endif
    k::native_mmvq_set_rdna_wave(0);
    k::native_mmvq_set_multi_exact(true);
    k::rdna_q3k_set_config(2, 0, 0, 0);
    if (!k::rdna_q3k_enabled() || !k::rdna_q6k_enabled()) { std::printf("SKIP: the RDNA Q3_K kernel is off here (STRATA_RDNA_Q6K=1 needed on a gfx11 card)\n"); return 77; }
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    std::mt19937 rng(4177);
    std::normal_distribution<float> nd(0.f, 1.f);
    long long cases = 0, bad = 0, fast_vs_generic = 0;
    for (const Shape& sh : kShapes) {
        const size_t qcol = k::native_q8_1_bytes(sh.n_in, 1);
        std::vector<float> x((size_t) kMaxCols * sh.n_in);
        for (auto& v : x) v = nd(rng);
        float* dx = nullptr; void* dq = nullptr; float* dy = nullptr; float* dy2 = nullptr; float* dy3 = nullptr;
        ck(cudaMalloc((void**) &dx, x.size() * 4), "malloc x");
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "h2d x");
        ck(cudaMalloc(&dq, qcol * kMaxCols), "malloc q");
        ck(cudaMalloc((void**) &dy, (size_t) kMaxCols * sh.n_out * 4), "malloc y");
        ck(cudaMalloc((void**) &dy2, (size_t) kMaxCols * sh.n_out * 4), "malloc y2");
        ck(cudaMalloc((void**) &dy3, (size_t) kMaxCols * sh.n_out * 4), "malloc y3");
        for (int c0 = 0; c0 < kMaxCols; c0 += 8)
            k::native_quantize_q8_1(dx + (size_t) c0 * sh.n_in, (uint8_t*) dq + qcol * (size_t) c0, sh.n_in, std::min(8, kMaxCols - c0), st);
        ck(cudaStreamSynchronize(st), "quantize");
        const size_t nb = (size_t) sh.n_out * (sh.n_in / 256);
        auto make = [&]() {
            std::vector<uint8_t> w(nb * 110);
            for (auto& b : w) b = (uint8_t) (rng() & 0xff);
            for (size_t blk = 0; blk < nb; ++blk) { const uint16_t h = sane_half(rng); std::memcpy(&w[blk * 110 + 108], &h, 2); }
            return w;
        };
        const Dev A = upload(make(), sh.n_in, sh.n_out), B = upload(make(), sh.n_in, sh.n_out);
        for (int T = 1; T <= kMaxCols; ++T) {
            ++cases;
            std::vector<std::string> notes;
            // G: generic
            k::rdna_q3k_set_config(0, 0, 0, 0);
            const auto G = run(A.w, dq, dy, sh.n_in, sh.n_out, T, st);
            // E: exact, 4 variants (repack registers the copy under the GGUF pointer)
            for (int repack = 0; repack < 2; ++repack)
                for (int hoist = 0; hoist < 2; ++hoist) {
                    if (repack) k::rdna_q3k_register(A.w, A.wp); else k::rdna_q3k_unregister(A.w);
                    k::rdna_q3k_set_config(2, repack, hoist, 0);
                    const long long d = ndiff(G, run(A.w, dq, dy, sh.n_in, sh.n_out, T, st));
                    if (d) { ++bad; char b[96]; std::snprintf(b, sizeof b, "exact repack=%d hoist=%d: %lld bits differ from generic", repack, hoist, d); notes.push_back(b); }
                }
            // F: fast order, repack / hoist change no bit
            k::rdna_q3k_unregister(A.w);
            k::rdna_q3k_set_config(1, 0, 0, 0);
            const auto F0 = run(A.w, dq, dy, sh.n_in, sh.n_out, T, st);
            fast_vs_generic += ndiff(G, F0);
            for (int repack = 0; repack < 2; ++repack)
                for (int hoist = 0; hoist < 2; ++hoist) {
                    if (!repack && !hoist) continue;
                    if (repack) k::rdna_q3k_register(A.w, A.wp); else k::rdna_q3k_unregister(A.w);
                    k::rdna_q3k_set_config(1, repack, hoist, 0);
                    const long long d = ndiff(F0, run(A.w, dq, dy, sh.n_in, sh.n_out, T, st));
                    if (d) { ++bad; char b[96]; std::snprintf(b, sizeof b, "fast repack=%d hoist=%d: %lld bits differ from fast", repack, hoist, d); notes.push_back(b); }
                }
            k::rdna_q3k_unregister(A.w);
            // P: the fused pair against two single launches, exact and fast, with and without the decode copies
            if (sh.n_out % 8 == 0)
                for (int mode = 1; mode <= 2; ++mode)
                    for (int repack = 0; repack < 2; ++repack) {
                        if (repack) { k::rdna_q3k_register(A.w, A.wp); k::rdna_q3k_register(B.w, B.wp); } else { k::rdna_q3k_unregister(A.w); k::rdna_q3k_unregister(B.w); }
                        k::rdna_q3k_set_config(mode, repack, 1, 1);
                        const auto S1 = run(A.w, dq, dy, sh.n_in, sh.n_out, T, st), S2 = run(B.w, dq, dy2, sh.n_in, sh.n_out, T, st);
                        ck(cudaMemset(dy, 0xff, (size_t) T * sh.n_out * 4), "m");
                        ck(cudaMemset(dy3, 0xff, (size_t) T * sh.n_out * 4), "m");
                        const bool took = k::native_mmvq_pair(11, A.w, B.w, dq, dy, dy3, sh.n_in, sh.n_out, T, st);
                        ck(cudaStreamSynchronize(st), "pair");
                        std::vector<uint32_t> P1((size_t) T * sh.n_out), P2((size_t) T * sh.n_out);
                        ck(cudaMemcpy(P1.data(), dy, P1.size() * 4, cudaMemcpyDeviceToHost), "d2h");
                        ck(cudaMemcpy(P2.data(), dy3, P2.size() * 4, cudaMemcpyDeviceToHost), "d2h");
                        if (!took || ndiff(S1, P1) || ndiff(S2, P2)) { ++bad; notes.push_back(took ? "fused pair differs from the two single launches" : "fused pair declined"); }
                    }
            k::rdna_q3k_unregister(A.w); k::rdna_q3k_unregister(B.w);
            if (!notes.empty() || T == 1 || T == kMaxCols) {
                std::string n;
                for (const auto& s : notes) n += ", " + s;
                std::printf("Q3_K %4dx%-4d cols %2d: %s%s\n", sh.n_in, sh.n_out, T, notes.empty() ? "ok" : "FAIL", n.c_str());
            }
        }
        cudaFree(A.w); cudaFree(A.wp); cudaFree(B.w); cudaFree(B.wp);
        cudaFree(dx); cudaFree(dq); cudaFree(dy); cudaFree(dy2); cudaFree(dy3);
    }
    const bool control = fast_vs_generic > 0;
    std::printf("control: the fast order differs from the generic kernel in %lld output bits over the run (must be > 0) -> %s\n", fast_vs_generic,
                control ? "ok" : "VACUOUS");
    std::printf("%s: %lld cases, %lld failing checks\n", bad == 0 && control ? "PASS" : "FAIL", cases, bad);
    return bad == 0 && control ? 0 : 1;
}
