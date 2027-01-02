// strata-q36 (Qwen3.6-35B-A3B): the comparison rule of the greedy pick (k_argmax, src/qwen35/q36_engine.cu), without the kernel around it.
//
// The pick starts from -inf and a start id, and a value replaces the best one only when it is larger.  In a row of NaN and -inf (after a device fault) no value
// ever is, so the start id comes out as the token.  It was 0x7fffffff, and the next step read the embedding table far outside its rows; it is a real id now.
// A row with a value above -inf picks as before: that value beats every start, whatever the start's id.  The largest value wins, the lowest id on ties, and
// NaN is passed over.  Pure: no GPU.
#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_Q36_ARGMAX_HD __host__ __device__
#else
#define STRATA_Q36_ARGMAX_HD
#endif

namespace strata::qwen35 {

constexpr int32_t kArgmaxStart = 0;   // the start id, so the pick of a row without a winner: in every vocabulary and every draft subset

/// (v, id) replaces the best so far: a larger value, or the same value with a lower id.  False for a NaN.
STRATA_Q36_ARGMAX_HD inline bool argmax_wins(float v, int32_t id, float best, int32_t best_id) {
    return v > best || (v == best && id < best_id);
}

}  // namespace strata::qwen35
