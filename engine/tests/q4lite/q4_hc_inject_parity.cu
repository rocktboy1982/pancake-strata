// q4_hc_inject_parity: STRATA_DECODE_FUSE_INJECT_NORM, GPU.  k_hc_inject_norm_rot (hc_inject + the group RMS + FWHT-128 of the hyper-connection read, one launch) must give
// the BITS of the two old launches in sequence: hc_inject_kernel (q4_glue.cu) and then k_hc_norm_rot (q4_hc.cu): the same h (the new residual state), hn and rot.
// hc = 4, D = 2048 (the Qwen4-35B-A3B hyper-connection read), N = 1 (decode) and N = 2..3 (the kernels take any N), several seeds and value scales.
// Exit 0 = every byte equal; 1 = a difference; 77 = no device (ctest SKIP).
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "q4_glue.hpp"
#include "q4_hc.hpp"

namespace gpu = strata::q4lite::gpu;

#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s:%d: %s -> %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); return 1; } } while (0)

static float* up(const std::vector<float>& v) {
    float* d = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&d), v.size() * sizeof(float)) != cudaSuccess) return nullptr;
    cudaMemcpy(d, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice);
    return d;
}

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) { std::printf("q4_hc_inject_parity: no device, skipped\n"); return 77; }
    const int hc = 4, D = 2048;
    const float eps = 1e-6f;
    int bad = 0, cases = 0;
    for (int N : {1, 2, 3}) {
        for (int seed = 1; seed <= 6; ++seed) {
            const float scale = (seed % 3 == 0) ? 40.0f : (seed % 3 == 1 ? 1.0f : 0.02f);
            std::mt19937 rng(1234u * seed + N);
            std::normal_distribution<float> nd(0.0f, scale);
            std::uniform_real_distribution<float> ur(-6.0f, 6.0f), uw(-0.5f, 0.5f);
            const size_t nh = static_cast<size_t>(N) * hc * D;
            std::vector<float> h(nh), y(static_cast<size_t>(N) * D), raw(static_cast<size_t>(N) * hc), w(static_cast<size_t>(hc) * D);
            for (auto& v : h) v = nd(rng);
            for (auto& v : y) v = nd(rng);
            for (auto& v : raw) v = ur(rng);
            for (auto& v : w) v = uw(rng);
            float *dh0 = up(h), *dh1 = up(h), *dy = up(y), *draw = up(raw), *dw = up(w);
            float *hn0 = nullptr, *rot0 = nullptr, *hn1 = nullptr, *rot1 = nullptr;
            CU(cudaMalloc(reinterpret_cast<void**>(&hn0), nh * sizeof(float)));
            CU(cudaMalloc(reinterpret_cast<void**>(&rot0), nh * sizeof(float)));
            CU(cudaMalloc(reinterpret_cast<void**>(&hn1), nh * sizeof(float)));
            CU(cudaMalloc(reinterpret_cast<void**>(&rot1), nh * sizeof(float)));
            CU(cudaMemset(hn0, 0, nh * sizeof(float)));
            CU(cudaMemset(rot0, 0, nh * sizeof(float)));
            CU(cudaMemset(hn1, 0, nh * sizeof(float)));
            CU(cudaMemset(rot1, 0, nh * sizeof(float)));
            // the old sequence
            gpu::hc_inject(dh0, dy, draw, N, hc, D, nullptr);
            gpu::hc_norm_rot_ref(dh0, dw, hc, D, eps, N, hn0, rot0, nullptr);
            // the fused launch
            gpu::hc_inject_norm_rot(dh1, dy, draw, dw, hc, D, eps, N, hn1, rot1, nullptr);
            CU(cudaDeviceSynchronize());
            std::vector<float> a(nh), b(nh);
            const struct { const char* name; float* x; float* z; } outs[3] = {{"h", dh0, dh1}, {"hn", hn0, hn1}, {"rot", rot0, rot1}};
            for (const auto& o : outs) {
                CU(cudaMemcpy(a.data(), o.x, nh * sizeof(float), cudaMemcpyDeviceToHost));
                CU(cudaMemcpy(b.data(), o.z, nh * sizeof(float), cudaMemcpyDeviceToHost));
                size_t nd_ = 0;
                for (size_t i = 0; i < nh; ++i) if (std::memcmp(&a[i], &b[i], 4) != 0) ++nd_;
                if (nd_) { std::printf("DIFF %s N=%d seed=%d: %zu of %zu elements differ\n", o.name, N, seed, nd_, nh); ++bad; }
            }
            ++cases;
            cudaFree(dh0); cudaFree(dh1); cudaFree(dy); cudaFree(draw); cudaFree(dw); cudaFree(hn0); cudaFree(rot0); cudaFree(hn1); cudaFree(rot1);
        }
    }
    std::printf("q4_hc_inject_parity: %d cases, %s\n", cases, bad ? "FAIL" : "bitwise equal");
    return bad ? 1 : 0;
}
