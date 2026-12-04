// hipblaslt_timing.hpp - the timing helpers shared by the offline tuner (terminal/tools/hip/tune_hipblaslt.cpp, via tune_logic.hpp) and the
// engine's startup autotune (hipblaslt_autotune.hpp, hipBLASLt program T5).  One copy: the tuner's `--measure amd` method (median of batch means,
// successive halving, deterministic shuffle, rotating operand sets, margin rule) is what the engine runs at start, so the two cannot drift.
// Host only: no HIP, no GPU.  The namespace keeps the name the tuner and its tests already use.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tune_logic {

// Median of a copy; for an even count the upper middle element (same convention as hl_h2h.cpp: v[n/2] after sort). 0 for an empty list.
inline double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// Successive halving, pass 1 -> pass 2: indices of the `keep` smallest times, ties broken by the lower index, returned in ascending index order.
// keep <= 0 or keep >= n keeps everything.
inline std::vector<size_t> halving_select(const std::vector<double> &ms, size_t keep) {
    std::vector<size_t> idx(ms.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
    if (keep == 0 || keep >= ms.size()) return idx;
    std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return ms[a] < ms[b]; });
    idx.resize(keep);
    std::sort(idx.begin(), idx.end());
    return idx;
}

// Margin rule: true when the incumbent stays (the winner is NOT faster than the incumbent by more than margin_pct percent).
// margin_pct <= 0 means "legacy": the incumbent never stays (the plain winner is taken), so this returns false.
inline bool keeps_incumbent(double incumbent_ms, double winner_ms, double margin_pct) {
    if (margin_pct <= 0.0) return false;
    if (!(incumbent_ms > 0.0) || !(winner_ms > 0.0)) return false;
    return !(winner_ms < incumbent_ms * (1.0 - margin_pct / 100.0));
}

// Deterministic shuffle (identical on every platform and standard library, unlike std::shuffle): splitmix64 + Fisher-Yates.
// The order of repetition `rep` of a run with `seed` depends only on (seed, rep, n).
inline uint64_t splitmix64(uint64_t &s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
inline std::vector<size_t> shuffled_order(size_t n, uint64_t seed, int rep) {
    std::vector<size_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = i;
    uint64_t s = seed ^ (0xD1B54A32D192ED03ull * (uint64_t)(rep + 1));
    for (size_t i = n; i > 1; --i) {
        const size_t j = (size_t)(splitmix64(s) % i);
        std::swap(v[i - 1], v[j]);
    }
    return v;
}

// Number of rotating operand sets: enough that nrot * set_bytes >= rot_bytes, at most max_sets, and shrunk until
// fixed_bytes + nrot * set_bytes <= 90% of free_bytes (never below 1).  A request of rot_bytes == 0 gives 1 (no rotation).
inline int rotation_sets(size_t set_bytes, size_t rot_bytes, int max_sets, size_t fixed_bytes, size_t free_bytes) {
    if (set_bytes == 0) return 1;
    size_t n = rot_bytes == 0 ? 1 : (rot_bytes + set_bytes - 1) / set_bytes;
    n = std::max<size_t>(1, std::min<size_t>(n, (size_t)std::max(1, max_sets)));
    while (n > 1 && fixed_bytes + n * set_bytes > free_bytes / 10 * 9) --n;
    return (int)n;
}

// Workspace-cap filter: a candidate is searched when it needs at most `search_cap` bytes; it may enter a table only when it needs at most `engine_cap`.
inline bool within_cap(size_t needed_ws, size_t cap) { return needed_ws <= cap; }

}  // namespace tune_logic
