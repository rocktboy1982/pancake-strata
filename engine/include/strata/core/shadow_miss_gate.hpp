#pragma once
// strata/core/shadow_miss_gate.hpp - STRATA_SHADOW_MISS_W (LEADS.md A27, old commit 4acc14d84; group J), header-only.
//
// STRATA_SHADOW_MISS=<gguf> lets a CPU-computed miss read its gate/up rows from a sub-2-bit shadow of the experts.  The router-share
// gate STRATA_SHADOW_MISS_W=<share> (0 < share < 1) keeps that for the entries that matter least: the entry reads the shadow only when
// its routing weight is under `share` of its token's weight sum.  The weights are the verifier's sink (GpuPlanSink::skip_w, published
// when pool_weights_wanted() says so): token t's k weights at w[t*k .. t*k+k).  No weights (a window that published none), a
// non-positive sum or a NaN weight: the entry does not read the shadow (the model's own rows, as without the switch).
#include <cstdint>
#include <cstdlib>

namespace strata::core {

/// STRATA_SHADOW_MISS_W's value: a share in (0, 1), else 0 (no gate: every miss reads the shadow).
inline float shadow_miss_share_parse(const char* v) {
    if (v == nullptr || v[0] == '\0') return 0.0f;
    char* end = nullptr;
    const double d = std::strtod(v, &end);
    return end != v && d > 0.0 && d < 1.0 ? (float) d : 0.0f;
}

/// May entry i (token i / k) read the shadow under `share`?  `w` null = no weights published.
inline bool shadow_miss_gate_open(const float* w, int64_t i, int64_t k, float share) {
    if (share <= 0.0f) return true;                       // no gate
    if (w == nullptr || k < 1 || i < 0) return false;
    const int64_t t = i / k;
    float sum = 0.0f;
    for (int64_t j = 0; j < k; ++j) sum += w[t * k + j];
    return sum > 0.0f && w[i] == w[i] && w[i] < share * sum;
}

}  // namespace strata::core
