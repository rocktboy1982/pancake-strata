// native_moe_cpu_sum_test: native_moe_combine_multi_cpu_sum (STRATA_CPU_REDUCE_MISS, LEADS.md Part X X16) against native_moe_combine_multi_cpu.
//   (a) the host sum has arrived: equal within float rounding (the CPU rows are added as one weighted sum, so not bitwise);
//   (b) the host sum never arrives (the flag stays 0, a small cap): the kernel returns, uses the raw rows, is BITWISE the plain combine, and counts *fell;
//   (c) a window whose tokens have no CPU row never waits (flag 0, *fell stays 0), gated and ungated shared expert alike.
// GPU, synthetic, no model.  Exit 77 = no GPU.  Build by hand (CUDA): nvcc -O2 -std=c++17 -I engine/include engine/tests/cuda/native_moe_cpu_sum_test.cu
// engine/src/kernels/cuda/native_moe.cu -o native_moe_cpu_sum_test (or through ctest on the GPU build: native_moe_cpu_sum_test).
#include "strata/core/xr_reduce.hpp"
#include "strata/kernels/native_moe.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); return 2; } } while (0)

int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd == 0) { std::printf("SKIP: no GPU\n"); return 77; }
    const int n = 4, K = 10;
    const int64_t N = 256;
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
    int bad = 0;
    for (int variant = 0; variant < 3; ++variant) {   // 0: some CPU rows, 1: some CPU rows and the gated shared expert, 2: no CPU row at all
        const bool gated = variant == 1, all_gpu = variant == 2;
        std::vector<float> w(n * K), y(n * K * N), hit(n * K * N), shared(n * N), sg(n);
        for (auto& v : w) v = uf(rng);
        for (auto& v : y) v = uf(rng);
        for (auto& v : hit) v = uf(rng);
        for (auto& v : shared) v = uf(rng);
        for (auto& v : sg) v = uf(rng);
        std::vector<int32_t> dst;
        for (int r = 0; r < n * K; ++r)
            if (all_gpu || rng() % 2 == 0) dst.push_back(r);
        if (!all_gpu && dst.size() == (size_t) n * K) dst.pop_back();   // at least one CPU row
        const int32_t cnt = (int32_t) dst.size();
        float *h_y = nullptr, *h_sum = nullptr;
        uint32_t *h_flag = nullptr, *h_fell = nullptr;
        CK(cudaHostAlloc((void**) &h_y, y.size() * 4, cudaHostAllocMapped));
        CK(cudaHostAlloc((void**) &h_sum, (size_t) n * N * 4, cudaHostAllocMapped));
        CK(cudaHostAlloc((void**) &h_flag, 64, cudaHostAllocMapped));
        CK(cudaHostAlloc((void**) &h_fell, 64, cudaHostAllocMapped));
        float *d_y = nullptr, *d_sum = nullptr;
        uint32_t *d_flag = nullptr, *d_fell = nullptr;
        CK(cudaHostGetDevicePointer((void**) &d_y, h_y, 0));
        CK(cudaHostGetDevicePointer((void**) &d_sum, h_sum, 0));
        CK(cudaHostGetDevicePointer((void**) &d_flag, h_flag, 0));
        CK(cudaHostGetDevicePointer((void**) &d_fell, h_fell, 0));
        std::memcpy(h_y, y.data(), y.size() * 4);
        float *d_w, *d_hit, *d_shared, *d_sg, *d_out, *d_out2;
        int32_t *d_dst, *d_cnt;
        CK(cudaMalloc((void**) &d_w, w.size() * 4));
        CK(cudaMalloc((void**) &d_hit, hit.size() * 4));
        CK(cudaMalloc((void**) &d_shared, shared.size() * 4));
        CK(cudaMalloc((void**) &d_sg, sg.size() * 4));
        CK(cudaMalloc((void**) &d_out, (size_t) n * N * 4));
        CK(cudaMalloc((void**) &d_out2, (size_t) n * N * 4));
        CK(cudaMalloc((void**) &d_dst, dst.size() * 4 + 4));
        CK(cudaMalloc((void**) &d_cnt, 4));
        CK(cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_hit, hit.data(), hit.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_shared, shared.data(), shared.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sg, sg.data(), sg.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_dst, dst.data(), dst.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_cnt, &cnt, 4, cudaMemcpyHostToDevice));
        cudaStream_t s;
        CK(cudaStreamCreate(&s));
        const float* gate = gated ? d_sg : nullptr;
        strata::kernels::native_moe_combine_multi_cpu(d_y, d_hit, d_dst, d_cnt, d_w, d_shared, gate, d_out, N, n, s);
        CK(cudaStreamSynchronize(s));
        std::vector<float> ref((size_t) n * N), got((size_t) n * N);
        CK(cudaMemcpy(ref.data(), d_out, ref.size() * 4, cudaMemcpyDeviceToHost));
        // (a) the host sum arrived
        strata::core::xr_reduce_group(w.data(), y.data(), dst.data(), cnt, K, N, n, h_sum);
        *(volatile uint32_t*) h_flag = 7u;
        *(volatile uint32_t*) h_fell = 0u;
        CK(cudaMemset(d_out2, 0, (size_t) n * N * 4));
        strata::kernels::native_moe_combine_multi_cpu_sum(d_y, d_sum, d_hit, d_dst, d_cnt, d_w, d_shared, gate, d_out2, N, n, s, d_flag, 7u, d_fell, 50000000ll);
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(got.data(), d_out2, got.size() * 4, cudaMemcpyDeviceToHost));
        double worst = 0;
        for (size_t i = 0; i < got.size(); ++i) worst = std::fmax(worst, std::fabs((double) got[i] - ref[i]));
        const bool ok_a = worst <= 1e-4 && *(volatile uint32_t*) h_fell == 0;
        std::printf("variant %d (a) host sum arrived: max |diff| %.3g, fell %u -> %s\n", variant, worst, *(volatile uint32_t*) h_fell, ok_a ? "ok" : "FAIL");
        bad += ok_a ? 0 : 1;
        // (b) it never arrives (all variants with a CPU row) / (c) nothing to wait for (variant 2)
        *(volatile uint32_t*) h_flag = 0u;
        *(volatile uint32_t*) h_fell = 0u;
        CK(cudaMemset(d_out2, 0, (size_t) n * N * 4));
        strata::kernels::native_moe_combine_multi_cpu_sum(d_y, d_sum, d_hit, d_dst, d_cnt, d_w, d_shared, gate, d_out2, N, n, s, d_flag, 7u, d_fell, 2000000ll);
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(got.data(), d_out2, got.size() * 4, cudaMemcpyDeviceToHost));
        const bool same = std::memcmp(got.data(), ref.data(), got.size() * 4) == 0;
        const uint32_t fell = *(volatile uint32_t*) h_fell;
        const bool ok_b = all_gpu ? (fell == 0 && worst <= 1e-4) : (same && fell == 1);
        std::printf("variant %d (%s) flag never raised: %s, fell %u -> %s\n", variant, all_gpu ? "c" : "b", all_gpu ? "no wait needed" : (same ? "bitwise the plain combine" : "DIFFERS"), fell, ok_b ? "ok" : "FAIL");
        bad += ok_b ? 0 : 1;
        cudaFree(d_w); cudaFree(d_hit); cudaFree(d_shared); cudaFree(d_sg); cudaFree(d_out); cudaFree(d_out2); cudaFree(d_dst); cudaFree(d_cnt);
        cudaFreeHost(h_y); cudaFreeHost(h_sum); cudaFreeHost(h_flag); cudaFreeHost(h_fell);
        cudaStreamDestroy(s);
    }
    std::printf(bad ? "native_moe_cpu_sum_test: %d FAILED\n" : "native_moe_cpu_sum_test: ok\n", bad);
    return bad ? 1 : 0;
}
