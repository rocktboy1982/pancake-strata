// src/prefill/gr_wn4_parity.cu - STRATA_HC_WN4 (nicejunjie/Strata-rdna3 3dbb40516): gr_write_norm_rs4, the 16-byte-access
// write + next-half norm of the prompt path's hyper-connection rows, against the scalar-path gr_write_norm_rs on the same
// synthetic inputs (N = 2560, 4 streams).  R, rs, the BF16 image xn16, its low half xn16_lo and the FP16 image must be the same
// bits (memcmp; the switch is classed Speed in conversation_disk_env.def on that claim).  Shapes: T 1 .. 4097, ldx 10240 /
// 10241 / 10304 (and 0 = D), xn16_lo off / on, FP16 image off / on.  gr_write_norm_rs4 must REFUSE (return false, write nothing)
// an ldx % 4 != 0 layout (10241) and a misaligned image base: those rows are left to the scalar kernel.  The reference is called
// with STRATA_HC_WN4 forced off, so it is always the existing kernel.  GPU, no model; exit 77 without a device.
#include "strata/prefill/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int N = 2560, HC = 4, D = N * HC;

template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) { std::printf("FAIL: cudaMalloc\n"); std::exit(2); }
    return p;
}

// 0 = identical (or correctly refused), 1 = failure
int check(int64_t T, int64_t ldx, bool lo, bool f16, uint32_t seed, cudaStream_t st) {
    std::mt19937 g(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int64_t ld = ldx > 0 ? ldx : D;
    const size_t xn_n = (size_t) (T - 1) * ld + D;   // the image's extent (rows T-1 ends at D)
    std::vector<float> R((size_t) T * D), bo((size_t) T * N), inj((size_t) T * HC), w(D);
    for (auto& x : R) x = nd(g) * (1.0f + 3.0f * (g() % 7 == 0));
    for (auto& x : bo) x = nd(g);
    for (auto& x : inj) x = nd(g) * 2.0f;
    for (auto& x : w) x = 0.5f + 0.2f * nd(g);
    float *dR0 = dalloc<float>(R.size()), *dR1 = dalloc<float>(R.size()), *dbo = dalloc<float>(bo.size());
    float *dinj = dalloc<float>(inj.size()), *dw = dalloc<float>(w.size());
    float *drs0 = dalloc<float>((size_t) T * HC), *drs1 = dalloc<float>((size_t) T * HC);
    uint16_t *dx0 = dalloc<uint16_t>(xn_n), *dx1 = dalloc<uint16_t>(xn_n), *dl0 = dalloc<uint16_t>(xn_n), *dl1 = dalloc<uint16_t>(xn_n);
    cudaMemcpy(dR0, R.data(), R.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dR1, R.data(), R.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dbo, bo.data(), bo.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dinj, inj.data(), inj.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
    cudaMemset(dx0, 0, xn_n * 2); cudaMemset(dx1, 0, xn_n * 2); cudaMemset(dl0, 0, xn_n * 2); cudaMemset(dl1, 0, xn_n * 2);
    cudaMemset(drs0, 0, (size_t) T * HC * 4); cudaMemset(drs1, 0, (size_t) T * HC * 4);
    const float eps = 1e-6f;
    strata::prefill::gr_write_norm_rs(dR0, dbo, dinj, HC, dw, eps, drs0, dx0, T, st, lo ? dl0 : nullptr, ldx, f16);
    const bool ran = strata::prefill::gr_write_norm_rs4(dR1, dbo, dinj, HC, dw, eps, drs1, dx1, T, st, ldx, lo ? dl1 : nullptr, f16);
    cudaStreamSynchronize(st);
    const bool must_refuse = ld % 4 != 0;
    int rc;
    if (must_refuse) {
        // refused: nothing launched, so R still equals the input and every output is still zero
        std::vector<float> r1(R.size()), s1((size_t) T * HC);
        std::vector<uint16_t> x1(xn_n), l1(xn_n);
        cudaMemcpy(r1.data(), dR1, r1.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(s1.data(), drs1, s1.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(x1.data(), dx1, x1.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(l1.data(), dl1, l1.size() * 2, cudaMemcpyDeviceToHost);
        std::vector<float> z((size_t) T * HC, 0.0f);
        std::vector<uint16_t> zx(xn_n, 0);
        const bool untouched = std::memcmp(r1.data(), R.data(), R.size() * 4) == 0 && std::memcmp(s1.data(), z.data(), z.size() * 4) == 0 &&
                               std::memcmp(x1.data(), zx.data(), zx.size() * 2) == 0 && std::memcmp(l1.data(), zx.data(), zx.size() * 2) == 0;
        rc = (!ran && untouched) ? 0 : 1;
        std::printf("%s T=%lld ldx=%lld lo=%d f16=%d: refused as required (ldx %% 4 != 0): returned %s, buffers %s\n", rc ? "FAIL" : "ok  ",
                    (long long) T, (long long) ldx, (int) lo, (int) f16, ran ? "true" : "false", untouched ? "untouched" : "WRITTEN");
    } else if (!ran) {
        std::printf("FAIL T=%lld ldx=%lld lo=%d f16=%d: gr_write_norm_rs4 refused aligned buffers\n", (long long) T, (long long) ldx, (int) lo, (int) f16);
        rc = 1;
    } else {
        std::vector<float> r0(R.size()), r1(R.size()), s0((size_t) T * HC), s1((size_t) T * HC);
        std::vector<uint16_t> x0(xn_n), x1(xn_n), l0(xn_n), l1(xn_n);
        cudaMemcpy(r0.data(), dR0, r0.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(r1.data(), dR1, r1.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(s0.data(), drs0, s0.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(s1.data(), drs1, s1.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(x0.data(), dx0, x0.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(x1.data(), dx1, x1.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(l0.data(), dl0, l0.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(l1.data(), dl1, l1.size() * 2, cudaMemcpyDeviceToHost);
        const bool okR = std::memcmp(r0.data(), r1.data(), r0.size() * 4) == 0;
        const bool okS = std::memcmp(s0.data(), s1.data(), s0.size() * 4) == 0;
        const bool okX = std::memcmp(x0.data(), x1.data(), x0.size() * 2) == 0;
        const bool okL = std::memcmp(l0.data(), l1.data(), l0.size() * 2) == 0;   // all zero in both when lo is off
        rc = okR && okS && okX && okL ? 0 : 1;
        std::printf("%s T=%lld ldx=%lld lo=%d f16=%d: R %s, rs %s, xn16 %s, xn16_lo %s\n", rc ? "FAIL" : "ok  ", (long long) T, (long long) ldx,
                    (int) lo, (int) f16, okR ? "same" : "DIFF", okS ? "same" : "DIFF", okX ? "same" : "DIFF", okL ? "same" : "DIFF");
    }
    cudaFree(dR0); cudaFree(dR1); cudaFree(dbo); cudaFree(dinj); cudaFree(dw);
    cudaFree(drs0); cudaFree(drs1); cudaFree(dx0); cudaFree(dx1); cudaFree(dl0); cudaFree(dl1);
    return rc;
}

}  // namespace

int main() {
    // the reference must be the existing kernel whatever the caller's environment says
#ifdef _WIN32
    _putenv_s("STRATA_HC_WN4", "0");
#else
    setenv("STRATA_HC_WN4", "0", 1);
#endif
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("gr_wn4_parity: no GPU device, skipped\n");
        return 77;
    }
    cudaStream_t st = nullptr;
    if (cudaStreamCreate(&st) != cudaSuccess) { std::printf("FAIL: stream\n"); return 1; }
    int fails = 0;
    uint32_t seed = 7;
    for (const int64_t T : {1, 7, 64, 257, 1000, 4097})
        for (const int64_t ldx : {(int64_t) 0, (int64_t) 10240, (int64_t) 10241, (int64_t) 10304})
            for (int lo = 0; lo < 2; ++lo)
                for (int f16 = 0; f16 < 2; ++f16) fails += check(T, ldx, lo != 0, f16 != 0, seed++, st);
    cudaStreamDestroy(st);
    std::printf("gr_wn4_parity: %d failures\n", fails);
    return fails ? 1 : 0;
}
