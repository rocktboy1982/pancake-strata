#pragma once
// LEADS.md Part W row B99, STRATA_PLE_ADMIT_GATHER=1 (default off; the bytes are the per-chunk gather's, exact).
//
// Today the prompt path gathers the PLE rows of ONE chunk on a thread while the GPU runs the chunk before it, into one of
// two pinned buffers (src/prefill/prefill.cpp `ple_gather`): the gather of chunk k+1 starts only when chunk k has been
// launched and its buffer's last upload is done, so the SSD queue goes idle between chunks and the first read of every
// chunk waits for the previous chunk's buffer.  With the switch on, ONE thread gathers the rows of the WHOLE prompt from
// admission on (block by block, in the chunk size, so a block is the very call the per-chunk path makes), into a
// prompt-sized host buffer; a chunk's gather then only copies its rows out of that buffer into its pinned buffer.  The
// rows of a token depend only on that token and the two before it (ngram_rows), so the rows, their layout (token-major,
// `bytes_per_token` each: 16 x 160 FP32, or 16 raw IQ4_NL rows with STRATA_PLE_COMPACT) and every byte are the same
// whatever the chunk plan is.
//
// MEMORY BOUND: rows x width x dtype = n_tokens x bytes_per_token (FP32: 16 x 160 x 4 = 10,240 B a token, 671 MB for a
// 64K prompt; raw IQ4_NL: 16 x 90 = 1,440 B a token, 94 MB).  A prompt whose buffer would exceed the cap
// (STRATA_PLE_ADMIT_GATHER_MAX_MB, default 1024) is refused here and reads per chunk as before; the engine logs the line
// `plan().why` builds.  The buffer is pageable host memory freed when the prompt's run ends.
//
// This header is the pure part (no engine, no GPU) so it can be tested on the CPU: ple_admit_test.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata::program::ple_admit {

inline constexpr uint64_t kDefaultCapMiB = 1024;

/// STRATA_PLE_ADMIT_GATHER as set (null: unset): on only for a value that starts with '1' (the switch convention of this tree).
inline bool env_on(const char* v) { return v != nullptr && v[0] == '1'; }

/// STRATA_PLE_ADMIT_GATHER_MAX_MB as set (null: unset), in bytes; unset, empty, zero or a value that is not a number: the default.
inline uint64_t cap_bytes_from(const char* v) {
    uint64_t mib = kDefaultCapMiB;
    if (v != nullptr && v[0] != '\0') {
        char* end = nullptr;
        const unsigned long long x = std::strtoull(v, &end, 10);
        if (end != v && *end == '\0' && x > 0) mib = (uint64_t) x;
    }
    return mib << 20;
}

struct Plan {
    bool use = false;
    uint64_t bytes = 0;       ///< the buffer: n_tokens x bytes_per_token
    uint64_t cap = 0;
    std::string why;          ///< the log line's reason (a refused plan says why)
};

/// The decision for a prompt of `n_tokens`: `bytes_per_token` is the width of ONE token's rows in the dtype the gather
/// writes (10,240 FP32, 1,440 raw IQ4_NL).  `uniform_buffers` is false when the two pinned buffers would take different
/// formats (one pageable, one pinned, with STRATA_PLE_COMPACT): the per-chunk path decides per buffer, so then it stays.
inline Plan plan(bool on, int64_t n_tokens, uint64_t bytes_per_token, uint64_t cap, bool uniform_buffers = true) {
    Plan p;
    p.cap = cap;
    if (!on) { p.why = "STRATA_PLE_ADMIT_GATHER is off"; return p; }
    if (n_tokens <= 0 || bytes_per_token == 0) { p.why = "no rows to gather"; return p; }
    if (!uniform_buffers) { p.why = "the two chunk buffers take different row formats: gathered per chunk"; return p; }
    if ((uint64_t) n_tokens > UINT64_MAX / bytes_per_token) { p.why = "the buffer size overflows"; return p; }
    p.bytes = (uint64_t) n_tokens * bytes_per_token;
    if (p.bytes > cap) {
        p.why = "the whole-prompt buffer (" + std::to_string(p.bytes >> 20) + " MiB: " + std::to_string((long long) n_tokens) +
                " tokens x " + std::to_string((unsigned long long) bytes_per_token) + " B) is over the cap of " +
                std::to_string(cap >> 20) + " MiB: gathered per chunk";
        p.bytes = 0;
        return p;
    }
    p.use = true;
    p.why = "the whole prompt's rows (" + std::to_string((p.bytes + (1u << 20) - 1) >> 20) + " MiB) are gathered at admission";
    return p;
}

/// (`Tok` is the prompt's token type: the engine passes int64_t, as ple_gather reads them.)
/// The rows of tokens [c0, c0 + T) of a prompt into `rows` (T x n_heads indices, token-major), exactly the loop of
/// prefill.cpp's `ple_gather`: the two tokens before position c0 come from `prev0` (the session's) and the prompt's own
/// first tokens.  `rows_fn(tok, pv, out)` is ngram_rows for one token with its two predecessors, oldest first.
template <class Tok, class RowsFn>
inline void rows_of_block(const Tok* tokens, const int32_t prev0[2], int64_t c0, int64_t T, int n_heads,
                          uint32_t* rows, RowsFn&& rows_fn) {
    auto at = [&](int64_t i) { return i < 2 ? prev0[i] : (int32_t) tokens[i - 2]; };   // prev0, then the tokens
    int32_t pv[2] = {at(c0), at(c0 + 1)};
    for (int64_t t = 0; t < T; ++t) {
        const int32_t tok = (int32_t) tokens[c0 + t];
        rows_fn(&tok, pv, rows + t * n_heads);
        pv[0] = pv[1];
        pv[1] = tok;
    }
}

/// Gathers a whole prompt block by block (`block` tokens, the chunk: the last one the rest) into `out`
/// (n x bytes_per_token).  `gather_fn(rows, T, dst, err)` is the per-chunk gather's call for one block (it writes
/// T x bytes_per_token bytes at `dst`); `on_block(end)` runs once tokens [0, end) are complete in `out`, in order; `stop`
/// (may be null) ends the walk between blocks.  Returns false on a gather error (message in `err`) or a stop.
template <class Tok, class RowsFn, class GatherFn, class BlockFn>
inline bool gather_prompt(const Tok* tokens, int64_t n, const int32_t prev0[2], int64_t block, int n_heads, size_t bytes_per_token,
                          uint8_t* out, std::vector<uint32_t>& rows_scratch, RowsFn&& rows_fn, GatherFn&& gather_fn,
                          BlockFn&& on_block, std::string& err, const std::atomic<bool>* stop = nullptr) {
    if (n <= 0) return true;
    if (block <= 0) block = n;
    for (int64_t c0 = 0; c0 < n; c0 += block) {
        if (stop != nullptr && stop->load()) { err = "stopped"; return false; }
        const int64_t T = std::min(block, n - c0);
        if (rows_scratch.size() < (size_t) (T * n_heads)) rows_scratch.resize((size_t) (T * n_heads));
        rows_of_block(tokens, prev0, c0, T, n_heads, rows_scratch.data(), rows_fn);
        if (!gather_fn(rows_scratch.data(), T, out + (size_t) c0 * bytes_per_token, err)) return false;
        on_block(c0 + T);
    }
    return true;
}

/// A chunk's rows out of the whole-prompt buffer into its pinned buffer: tokens [c0, c0 + T), the same bytes the per-chunk
/// gather would have written there.
inline void copy_chunk(const uint8_t* whole, int64_t c0, int64_t t0, int64_t t1, size_t bytes_per_token, uint8_t* dst) {
    if (t1 <= t0) return;
    std::memcpy(dst + (size_t) t0 * bytes_per_token, whole + (size_t) (c0 + t0) * bytes_per_token,
                (size_t) (t1 - t0) * bytes_per_token);
}

}  // namespace strata::program::ple_admit
