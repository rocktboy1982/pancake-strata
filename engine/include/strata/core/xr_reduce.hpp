// include/strata/core/xr_reduce.hpp - the host side of STRATA_CPU_REDUCE_MISS (LEADS.md Part X X16, bsorensen110 41a7a00ac0; off by default).
// A decode window's layer has `n` tokens x K routed rows.  The GPU's plan lists the rows it computes itself (`gpu_dst`: row = token * K + j, group-relative);
// every other row was computed by the CPU pool into `y` ([token][K][N]).  xr_reduce_group sums, per token, the router-weighted CPU rows into
// out[token][N] in row order (one fused multiply-add per element and row); a token with no CPU row gets zeros.  Header-only, no GPU:
// engine/src/core/xr_reduce_test.cpp.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::core {

/// Returns the number of CPU rows summed.  At most 32 rows per token (K <= 32) and 8 tokens are honoured by the callers; a `gpu_dst` entry outside
/// 0 .. n * K - 1 is ignored.
inline int64_t xr_reduce_group(const float* w, const float* y, const volatile int32_t* gpu_dst, int32_t ng, int K, int64_t N, int n, float* out) {
    uint32_t gpu_rows[16] = {};   // per token: bit j = row j is the GPU's
    for (int32_t i = 0; i < ng; ++i) {
        const int32_t r = gpu_dst[i];
        if (r >= 0 && r / K < n && r / K < 16) gpu_rows[r / K] |= 1u << (r % K);
    }
    int64_t cpu_rows = 0;
    for (int t = 0; t < n && t < 16; ++t) {
        float* acc = out + (size_t) t * (size_t) N;
        std::memset(acc, 0, (size_t) N * sizeof(float));
        for (int e = 0; e < K; ++e) {
            if (gpu_rows[t] >> e & 1u) continue;
            ++cpu_rows;
            const float we = w[(size_t) t * (size_t) K + (size_t) e];
            const float* ye = y + ((size_t) t * (size_t) K + (size_t) e) * (size_t) N;
            for (int64_t c = 0; c < N; ++c) acc[c] = std::fma(ye[c], we, acc[c]);
        }
    }
    return cpu_rows;
}

}  // namespace strata::core
