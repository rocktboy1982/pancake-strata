// q36_argmax_nan_test: strata-q36's two-stage greedy pick (src/qwen35/q36_argmax.cuh, the k_argmax of q36_engine.cu) on a GPU.
// A row of only NaN or -inf gives token 0 (it kept the sentinel id 0x7fffffff, which then indexed the embedding table: LEADS.md
// Part X, DamirLukina88 d5ba8b3333); a normal row gives its largest value, the lowest id on ties.  Build by hand:
//   nvcc -O2 -std=c++17 -I engine/src/qwen35 engine/tests/cuda/q36_argmax_nan_test.cu -o q36_argmax_nan_test   (run: ./q36_argmax_nan_test)
#include <cmath>
#include <limits>
#include <cstdio>
#include <vector>

constexpr int kThreads = 256;
#include "q36_argmax.cuh"

constexpr int kArgBlocks = 128;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); return 2; } } while (0)

int main() {
    const int V = 5000, rows = 5;
    std::vector<float> h((size_t) V * rows);
    for (int i = 0; i < V; ++i) h[i] = std::nanf("");                                   // row 0: all NaN
    for (int i = 0; i < V; ++i) h[(size_t) V + i] = -std::numeric_limits<float>::infinity();                          // row 1: all -inf
    for (int i = 0; i < V; ++i) h[(size_t) 2 * V + i] = (float) ((i * 37) % 1000) * 0.01f;   // row 2: a normal row
    for (int i = 0; i < V; ++i) h[(size_t) 3 * V + i] = 1.0f;                           // row 3: all ties -> id 0
    for (int i = 0; i < V; ++i) h[(size_t) 4 * V + i] = (i == 4321) ? 9.0f : (i % 2 ? -std::numeric_limits<float>::infinity() : std::nanf(""));   // row 4: one finite value among NaN / -inf
    float* d = nullptr; int32_t* out = nullptr; float* pv = nullptr; int32_t* pi = nullptr;
    CK(cudaMalloc(&d, h.size() * 4)); CK(cudaMalloc(&out, rows * 4));
    CK(cudaMalloc(&pv, (size_t) rows * 128 * 4)); CK(cudaMalloc(&pi, (size_t) rows * 128 * 4));
    CK(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(out, 0x55, rows * 4));
    k_argmax<<<dim3(kArgBlocks, rows), kThreads>>>(d, V, out, pv, pi, false);
    k_argmax<<<dim3(1, rows), kThreads>>>(d, kArgBlocks, out, pv, pi, true);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    int32_t r[rows];
    CK(cudaMemcpy(r, out, rows * 4, cudaMemcpyDeviceToHost));
    int best = 0;
    for (int i = 1; i < V; ++i) if (h[(size_t) 2 * V + i] > h[(size_t) 2 * V + best]) best = i;
    const int want[rows] = {0, 0, best, 0, 4321};
    int bad = 0;
    for (int i = 0; i < rows; ++i) if (r[i] != want[i]) { std::printf("FAIL row %d: got %d want %d\n", i, r[i], want[i]); ++bad; }
    for (int i = 0; i < rows; ++i) if (r[i] < 0 || r[i] >= V) { std::printf("FAIL row %d: id %d outside the vocabulary\n", i, r[i]); ++bad; }
    if (bad) return 1;
    std::printf("q36_argmax_nan_test: %d rows PASS\n", rows);
    return 0;
}
