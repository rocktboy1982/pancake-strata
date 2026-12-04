// src/kernels/rdna_unr_parity.cpp - STRATA_RDNA_UNR (include/strata/kernels/rdna_unr.hpp): the RDNA dense decode GEMVs of rdna_mmvq.cu with the K loop
// unrolled 1 / 2 / 4 / 8 times against the tree's own counts, BYTE FOR BYTE (the FMA chain of a column is not reordered by `#pragma unroll`, so the
// output must be bitwise the same; any difference is a bug, not a tolerance), and with --time the launch time of each count on dense shapes (the
// box microbench of best-bets R12: kill when no count is 3% faster than the default).
//
//   rdna_unr_parity            (ctest, STRATA_RDNA_Q6K=1)  every format x shape x column count 1..8, default vs 1 / 2 / 4 / 8, memcmp
//   rdna_unr_parity --time     the same formats on dense shapes, microseconds a launch and GB/s of weights for every count
//
// Q6_K (14), IQ4_XS (23), IQ3_S (21) from one column; Q4_K (12) / Q5_K (13) from 4 columns (STRATA_RDNA_KQ_ALL is unset, as in rdna_mmvq_parity).
// Exit 77 (skip): no device, a wave64 device, or the RDNA kernels are not built / not enabled here.  GPU, synthetic, no model.
#include "strata/kernels/rdna_unr.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace strata::kernels {   // rdna_mmvq.cu (declared there and in native_mmvq.cu, not in a header)
bool rdna_q6k_enabled();
bool rdna_q6k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q6k_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream, const void* w2, float* y2, int n_out2);
bool rdna_kq_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_kq_mmvq2(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream, const void* w2, float* y2, int n_out2);
}  // namespace strata::kernels
namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
struct Fmt { int type; const char* name; int bytes; int d_off[2]; int min_cols; };   // 256-value blocks
constexpr Fmt kFmts[] = {
    {12, "Q4_K", 144, {0, 2}, 4}, {13, "Q5_K", 176, {0, 2}, 4}, {14, "Q6_K", 210, {208, -1}, 1}, {23, "IQ4_XS", 136, {0, -1}, 1}, {21, "IQ3_S", 110, {0, -1}, 1},
};
struct Shape { int n_in, n_out; };
constexpr int kUnr[] = {0, 1, 2, 4, 8};   // 0 = the tree's counts

uint16_t sane_half(std::mt19937& rng) {   // a normal fp16 in +-[2^-10, 2^-5)
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}
std::vector<uint8_t> random_weights(std::mt19937& rng, const Fmt& f, int n_in, int n_out) {
    const size_t nb = (size_t) n_out * (n_in / 256);
    std::vector<uint8_t> w(nb * f.bytes);
    for (auto& b : w) b = (uint8_t) (rng() & 0xff);
    for (size_t blk = 0; blk < nb; ++blk)
        for (int off : f.d_off)
            if (off >= 0) {
                const uint16_t h = sane_half(rng);
                std::memcpy(w.data() + blk * f.bytes + off, &h, 2);
            }
    return w;
}
std::vector<uint8_t> random_q81(std::mt19937& rng, int n_in, int ncols) {   // q8_1 blocks: half2 ds (d, s), int8 qs[32]
    std::vector<uint8_t> x((size_t) ncols * (n_in / 32) * 36);
    for (auto& b : x) b = (uint8_t) (rng() & 0xff);
    for (size_t blk = 0; blk < x.size() / 36; ++blk)
        for (int off : {0, 2}) {
            const uint16_t h = sane_half(rng);
            std::memcpy(x.data() + blk * 36 + off, &h, 2);
        }
    return x;
}
struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n) { ck(cudaMalloc(&p, std::max<size_t>(n, 16)), "malloc"); }
    ~Dev() { (void) cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
};
bool launch(const Fmt& f, const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    return f.type == 14 ? k::rdna_q6k_mmvq(w, x, y, n_in, n_out, ncols, s) : k::rdna_kq_mmvq(f.type, w, x, y, n_in, n_out, ncols, s);
}
}  // namespace

int main(int argc, char** argv) {
    const bool timing = argc > 1 && std::string(argv[1]) == "--time";
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) { std::printf("rdna_unr_parity: no device, skipped\n"); return 77; }
    if (!k::rdna_q6k_enabled()) { std::printf("rdna_unr_parity: the RDNA kernels are not enabled here (STRATA_RDNA_Q6K=1 on gfx11 / gfx12), skipped\n"); return 77; }
    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s), "stream");
    std::mt19937 rng(2012);
    int fails = 0, cases = 0;
    const std::vector<Shape> shapes = timing ? std::vector<Shape>{{2048, 4096}, {2048, 512}, {512, 2048}, {4096, 2048}, {2048, 8192}}
                                             : std::vector<Shape>{{2560, 1000}, {4096, 257}, {256, 8}, {2048, 64}, {768, 40}};
    const int max_cols = timing ? 6 : 8;
    for (const Fmt& f : kFmts)
        for (const Shape& sh : shapes) {
            const std::vector<uint8_t> hw = random_weights(rng, f, sh.n_in, sh.n_out);
            Dev dw(hw.size());
            ck(cudaMemcpy(dw.p, hw.data(), hw.size(), cudaMemcpyHostToDevice), "w");
            for (int nc = f.min_cols; nc <= max_cols; ++nc) {
                if (timing && nc != 1 && nc != 2 && nc != 4 && nc != 6) continue;
                const std::vector<uint8_t> hx = random_q81(rng, sh.n_in, nc);
                Dev dx(hx.size()), dy((size_t) nc * sh.n_out * 4);
                ck(cudaMemcpy(dx.p, hx.data(), hx.size(), cudaMemcpyHostToDevice), "x");
                std::vector<float> ref;
                double base_us = 0.0;
                std::string line;
                for (int unr : kUnr) {
                    k::rdna_unr_test_override(unr);
                    ck(cudaMemset(dy.p, 0xff, (size_t) nc * sh.n_out * 4), "sentinel");
                    if (!launch(f, dw.p, dx.p, (float*) dy.p, sh.n_in, sh.n_out, nc, s)) { std::printf("  %s %dx%d nc %d: the RDNA kernel declined, skipped\n", f.name, sh.n_in, sh.n_out, nc); break; }
                    ck(cudaStreamSynchronize(s), "sync");
                    std::vector<float> y((size_t) nc * sh.n_out);
                    ck(cudaMemcpy(y.data(), dy.p, y.size() * 4, cudaMemcpyDeviceToHost), "y");
                    if (unr == 0) ref = y;
                    else {
                        ++cases;
                        if (std::memcmp(y.data(), ref.data(), y.size() * 4) != 0) {
                            ++fails;
                            std::printf("FAIL %s %dx%d nc %d unroll %d: not byte-identical to the default\n", f.name, sh.n_in, sh.n_out, nc, unr);
                        }
                    }
                    if (timing) {
                        cudaEvent_t e0, e1;
                        ck(cudaEventCreate(&e0), "ev");
                        ck(cudaEventCreate(&e1), "ev");
                        for (int i = 0; i < 20; ++i) launch(f, dw.p, dx.p, (float*) dy.p, sh.n_in, sh.n_out, nc, s);
                        ck(cudaStreamSynchronize(s), "warm");
                        constexpr int kReps = 400;
                        ck(cudaEventRecord(e0, s), "rec");
                        for (int i = 0; i < kReps; ++i) launch(f, dw.p, dx.p, (float*) dy.p, sh.n_in, sh.n_out, nc, s);
                        ck(cudaEventRecord(e1, s), "rec");
                        ck(cudaEventSynchronize(e1), "ev sync");
                        float ms = 0.0f;
                        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                        const double us = 1000.0 * ms / kReps;
                        if (unr == 0) base_us = us;
                        char buf[96];
                        std::snprintf(buf, sizeof buf, "  unr %s%d: %.2f us (%.0f GB/s, %+.1f%%)", unr == 0 ? "default " : "", unr, us, hw.size() / (us * 1e3), 100.0 * (base_us / us - 1.0));
                        line += buf;
                        (void) cudaEventDestroy(e0);
                        (void) cudaEventDestroy(e1);
                    }
                }
                if (timing && !line.empty()) std::printf("%s %dx%d nc %d:%s\n", f.name, sh.n_in, sh.n_out, nc, line.c_str());
            }
        }
    k::rdna_unr_test_override(-1);
    if (!timing) std::printf("rdna_unr_parity: %d comparisons, %s\n", cases, fails ? "FAILED" : "every unroll count is byte-identical to the default");
    return fails ? 1 : 0;
}
