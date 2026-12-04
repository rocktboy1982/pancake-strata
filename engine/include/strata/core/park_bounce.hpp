// STRATA_PARK_BOUNCE=1 (LEADS.md Part X X12, QuinnData 80aa020223 / 0eda2395ca, MIT; off by default, same bytes): a park's device ->
// pageable-host copy goes through two pinned 4 MiB buffers - the DMA of one chunk runs while the CPU copies the one before into
// the pageable target - instead of the driver's pageable path with a sync per segment (their number: about 2.8 GB/s on a park, RTX 4090).
// The copy engine is here so that a GPU test can run it on its own (tests/cuda/park_bounce_test.cu); the switch, the pointer-kind
// checks and the buffers are in src/core/conversation_snapshot.cpp.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::core {

inline constexpr size_t kParkBounceChunk = (size_t) 4 << 20;    ///< one bounce buffer; the pinned block holds two
inline constexpr size_t kParkBounceMin = (size_t) 1 << 20;      ///< smaller copies take the plain path

/// Copy `n` bytes from device `src` to pageable `dst` through `bounce` (2 * kParkBounceChunk pinned bytes) on stream `s`, with two
/// events.  `beat()` is called after every chunk (the park's progress heartbeat).  On an error nothing is left in flight.
template <class Beat>
inline cudaError_t park_bounce_copy(void* dst, const void* src, size_t n, uint8_t* bounce, cudaStream_t s, cudaEvent_t ev0,
                                    cudaEvent_t ev1, Beat&& beat) {
    constexpr size_t C = kParkBounceChunk;
    cudaEvent_t ev[2] = {ev0, ev1};
    const uint8_t* sp = static_cast<const uint8_t*>(src);
    uint8_t* dp = static_cast<uint8_t*>(dst);
    const size_t nch = (n + C - 1) / C;
    auto len = [&](size_t k) { return std::min(C, n - k * C); };
    auto launch = [&](size_t k) {
        cudaError_t e = cudaMemcpyAsync(bounce + (k & 1) * C, sp + k * C, len(k), cudaMemcpyDeviceToHost, s);
        if (e == cudaSuccess) e = cudaEventRecord(ev[k & 1], s);
        return e;
    };
    cudaError_t e = nch ? launch(0) : cudaSuccess;
    for (size_t k = 0; k < nch && e == cudaSuccess; ++k) {
        if (k + 1 < nch) e = launch(k + 1);
        if (e == cudaSuccess) e = cudaEventSynchronize(ev[k & 1]);
        if (e == cudaSuccess) std::memcpy(dp + k * C, bounce + (k & 1) * C, len(k));
        beat();
    }
    if (e != cudaSuccess) (void) cudaStreamSynchronize(s);   // nothing left in flight into the buffers
    return e;
}

}  // namespace strata::core
