// STRATA_PLE_EARLY=1 (default off): the PLE rows of the tokens a request is going to READ are read from the SSD into the PLE reader's row cache on a thread of
// their own, from the moment the request knows where it resumes (before the park of the previous conversation, the restore and the drafter's ring rebuild),
// instead of when the first prompt chunk asks for them.  The rows depend only on the token ids and the two before them, and the cache hands back the bytes the
// SSD held, so the prompt pass gathers exactly the rows it always did; only the wait for the SSD moves earlier.  Why it can matter (LEADS.md Part AA.7): the
// default `--ple-io direct` reads each row as an unbuffered 4 KiB page, the table (28.8 GB) is not resident on a 63 GB box, and a one-chunk follow-up
// read has no earlier chunk's compute to hide the first gather behind.  Header-only, no GPU: tests/program/ple_early_test.cpp.
#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::program {

/// "1" = on; unset, empty or anything else = off.
inline bool ple_early_parse(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }

inline constexpr int64_t kPleEarlyMinTokens = 64;      ///< a shorter read is not worth a thread (the windows read it)
inline constexpr int64_t kPleEarlyMaxTokens = 4096;   ///< 65,536 rows: the first chunks of a long prompt only (a long cold read overlaps its later gathers with compute, which a blocking pre-read would give up) and far below the 1,048,576-row cache
inline constexpr int64_t kPleEarlySlice = 512;         ///< tokens per gather_batch call (5 MB of scratch)

struct PleEarlyPlan {
    int64_t from = 0, upto = 0;   ///< the tokens [from, upto) are warmed; upto == from: nothing
};

/// The read starts at `from` (the deepest reused point the request will resume at) in a prompt of `n` tokens.
inline PleEarlyPlan ple_early_plan(int64_t from, int64_t n) {
    PleEarlyPlan p;
    if (from < 0 || n - from < kPleEarlyMinTokens) { p.from = p.upto = std::max<int64_t>(from, 0); return p; }
    p.from = from;
    p.upto = std::min<int64_t>(n, from + kPleEarlyMaxTokens);
    return p;
}

}  // namespace strata::program
