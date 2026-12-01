// park_bounce_test: park_bounce_copy (include/strata/core/park_bounce.hpp, STRATA_PARK_BOUNCE, LEADS.md Part X X12) gives the same bytes
// as a plain cudaMemcpy, for sizes below / at / above one 4 MiB chunk and not a multiple of it, into a pageable target, and it calls the
// heartbeat once per chunk.  Build by hand:
//   nvcc -O2 -std=c++17 -I engine/include engine/tests/cuda/park_bounce_test.cu -o park_bounce_test   (run: ./park_bounce_test; exit 77 = no GPU)
#include "strata/core/park_bounce.hpp"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); return 2; } } while (0)

int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd == 0) { std::printf("SKIP: no GPU\n"); return 77; }
    using namespace strata::core;
    const size_t C = kParkBounceChunk;
    uint8_t* bounce = nullptr;
    CK(cudaHostAlloc((void**) &bounce, 2 * C, cudaHostAllocPortable));
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    cudaEvent_t e0, e1;
    CK(cudaEventCreateWithFlags(&e0, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&e1, cudaEventDisableTiming));
    const size_t sizes[] = {kParkBounceMin, C - 1, C, C + 1, 2 * C, 2 * C + 12345, 5 * C + 7, 1};
    std::mt19937_64 rng(7);
    int bad = 0;
    for (size_t n : sizes) {
        std::vector<uint8_t> host(n), got(n, 0xAB);
        for (auto& b : host) b = (uint8_t) rng();
        uint8_t* dev = nullptr;
        CK(cudaMalloc((void**) &dev, n));
        CK(cudaMemcpy(dev, host.data(), n, cudaMemcpyHostToDevice));
        int beats = 0;
        const cudaError_t e = park_bounce_copy(got.data(), dev, n, bounce, s, e0, e1, [&] { ++beats; });
        const size_t want_beats = (n + C - 1) / C;
        if (e != cudaSuccess) { std::printf("FAIL n=%zu: %s\n", n, cudaGetErrorString(e)); ++bad; }
        else if (got != host) { std::printf("FAIL n=%zu: bytes differ\n", n); ++bad; }
        else if ((size_t) beats != want_beats) { std::printf("FAIL n=%zu: %d beats, want %zu\n", n, beats, want_beats); ++bad; }
        else std::printf("n=%zu identical, %d chunk(s)\n", n, beats);
        CK(cudaFree(dev));
    }
    // a failing copy (a bad source pointer) reports the error and leaves nothing in flight
    {
        std::vector<uint8_t> got(2 * C, 0);
        const cudaError_t e = park_bounce_copy(got.data(), (const void*) 0x10, 2 * C, bounce, s, e0, e1, [] {});
        if (e == cudaSuccess) { std::printf("FAIL: a bad source did not fail\n"); ++bad; }
        else std::printf("bad source reported: %s\n", cudaGetErrorString(e));
        (void) cudaGetLastError();
        CK(cudaStreamSynchronize(s));
    }
    std::printf(bad ? "RESULT: %d failed\n" : "RESULT: park_bounce_test PASS\n", bad);
    return bad ? 1 : 0;
}
