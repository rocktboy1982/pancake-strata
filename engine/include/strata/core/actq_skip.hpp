// include/strata/core/actq_skip.hpp - STRATA_SKIP_UNUSED_ACTQ (LEADS.md Part Z Z6; the idea of Juud_engine's JUUD_SKIP_UNUSED_ACTQ as Xolotl (MIT) ported it; own code, off by default).
// On one GPU (no helper card, no peer) a decode token whose every routed expert is on the card (kind >= 0) or skipped (kind -2, STRATA_ROUTE_TAIL_SKIP) has no CPU job, so nothing reads its
// quantized activation row: the quantization is skipped.  The CPU jobs and their bits are unchanged.  Header-only: src/core/actq_skip_test.cpp.
#pragma once

#include <cstdint>

namespace strata::core {

/// "1" = on; unset, empty or anything else = off.
inline bool actq_skip_parse(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }

/// true: token's k kinds have no CPU expert (-1) and `on` (the switch with one GPU): skip its activation quantization.
inline bool actq_token_unused(bool on, const int32_t* kind, int k) {
    if (!on) return false;
    for (int j = 0; j < k; ++j)
        if (!(kind[j] >= 0 || kind[j] == -2)) return false;
    return true;
}

}  // namespace strata::core
