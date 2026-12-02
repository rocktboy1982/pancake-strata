// STRATA_RESIDENT_DUP (default off): the hot swap set kept in RAM twice.  In the resident RAM mode the compact copy holds the experts no
// GPU cache slot holds, and an adaptive swap (`in` from RAM into the slot of `out`) first copies `out` back from its slot into an exchange
// buffer, then a host memcpy commit puts those bytes into `in`'s place of the copy (resident_stage_swaps / commit_exchanges).  Weights are
// read-only, so a GPU-cached expert that also has a slot in the copy needs neither: the swap is one H2D copy, as in the arena mode, and
// both experts keep their slots (`in`'s slot becomes the duplicate, `out`'s the only copy).  The prompt path's lend region is the same
// thing today (GPU-held experts that keep a RAM slot); this header chooses MORE of them: the GPU-cached experts the adaptive tier is most
// likely to evict (the coldest by profile rank), within the RAM the host has to spare.
//
// Pure and header-only (tests/core/resident_dup_test.cpp: a host model of the ownership table and of the swap decision).  The planner
// only appends slots to the plan's offset table (`kNoSlot` = no slot), like append_stage_lend_regions; nothing else changes.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::core {

inline constexpr uint64_t kResidentDupNoSlot = ~uint64_t{0};   // = detail::kNoCacheComplement
inline constexpr uint64_t kResidentDupAutoCap = 8ull << 30;    // `auto`: at most this much (N), less what the host has to spare
inline constexpr uint64_t kResidentDupReserve = 4ull << 30;    // RAM left free after the copy and the duplicates, at least

struct ResidentDupSpec {
    bool on = false;
    bool automatic = false;    // STRATA_RESIDENT_DUP=auto: min(spare - reserve, kResidentDupAutoCap)
    bool by_count = false;     // STRATA_RESIDENT_DUP=<n>n: that many experts (still bounded by the spare RAM)
    uint64_t bytes = 0;        // STRATA_RESIDENT_DUP=<GiB>
    uint64_t count = 0;
};

/// "" / unset / 0 / off: off.  "auto": the default size.  "<x>": x GiB (decimal allowed).  "<n>n": n experts.  Anything else: off
/// (a mistyped switch changes nothing).
inline ResidentDupSpec parse_resident_dup(const char* v) {
    ResidentDupSpec s;
    if (v == nullptr || v[0] == '\0') return s;
    if (std::strcmp(v, "auto") == 0) { s.on = true; s.automatic = true; return s; }
    char* end = nullptr;
    const double x = std::strtod(v, &end);
    if (end == v || !(x > 0.0) || x > 1.0e9) return s;
    if (*end == '\0') { s.on = true; s.bytes = (uint64_t) (x * 1073741824.0); return s; }
    if ((*end == 'n' || *end == 'N') && end[1] == '\0' && x >= 1.0) { s.on = true; s.by_count = true; s.count = (uint64_t) x; return s; }
    return s;
}

/// The bytes the duplicates may take: the request (the switch's GiB, or `auto`'s cap; a count is bounded by the spare RAM only), cut to
/// what is left of `available` after the copy (`copy_bytes`) and the reserve.  0 = nothing can be kept (the behaviour of today).
inline uint64_t resident_dup_cap_bytes(const ResidentDupSpec& s, uint64_t available, uint64_t copy_bytes, uint64_t reserve) {
    if (!s.on || available <= copy_bytes) return 0;
    const uint64_t spare = available - copy_bytes;
    const uint64_t room = spare > reserve ? spare - reserve : 0;
    const uint64_t asked = s.by_count ? std::numeric_limits<uint64_t>::max() : s.automatic ? kResidentDupAutoCap : s.bytes;
    return std::min(room, asked);
}

struct ResidentDupCandidate {
    size_t index;        // layer * n_expert + expert
    uint32_t rank_pos;   // position in the profile (0 = hottest); UINT32_MAX = not in the profile (the coldest)
    int32_t slot;        // the GPU cache slot it sits in (a tie-break: the cache fills hottest first, so a high slot is a cold one)
};

/// The candidates in the order they are kept: coldest first (highest rank position, then highest slot, then highest index).
/// Deterministic: no two candidates compare equal.
inline std::vector<size_t> order_resident_dup(std::vector<ResidentDupCandidate> c) {
    std::sort(c.begin(), c.end(), [](const ResidentDupCandidate& a, const ResidentDupCandidate& b) {
        if (a.rank_pos != b.rank_pos) return a.rank_pos > b.rank_pos;
        if (a.slot != b.slot) return a.slot > b.slot;
        return a.index > b.index;
    });
    std::vector<size_t> out;
    out.reserve(c.size());
    for (const auto& x : c) out.push_back(x.index);
    return out;
}

/// Gives the first of `order` that have no slot yet one at the end of the copy (`bytes` grows), while they fit in `cap_bytes` and
/// `max_count`.  An expert that already has a slot (the complement, a lend region, a repeat) is skipped, one that does not fit is skipped
/// (a smaller one may).  Returns how many were kept; `taken` their bytes.
inline int64_t append_resident_dup(std::vector<uint64_t>& offsets, uint64_t& bytes, int64_t n_expert,
                                   const std::vector<uint64_t>& layer_blob_bytes, const std::vector<size_t>& order,
                                   uint64_t cap_bytes, uint64_t max_count, uint64_t& taken) {
    taken = 0;
    int64_t kept = 0;
    if (n_expert <= 0) return 0;
    for (const size_t index : order) {
        if ((uint64_t) kept >= max_count) break;
        if (index >= offsets.size() || offsets[index] != kResidentDupNoSlot) continue;
        const size_t layer = index / (size_t) n_expert;
        if (layer >= layer_blob_bytes.size()) continue;
        const uint64_t b = layer_blob_bytes[layer];
        if (b == 0 || b > cap_bytes - taken) continue;
        offsets[index] = bytes;
        bytes += b;
        taken += b;
        ++kept;
    }
    return kept;
}

/// The swap decision of resident_stage_swaps: an `out` that has no slot in the copy is copied back (and its bytes take `in`'s place);
/// one that has a slot is not.  (`in` must have one.)
inline bool resident_swap_needs_copy_back(const std::vector<uint64_t>& offsets, size_t in, size_t out) {
    return in < offsets.size() && out < offsets.size() && offsets[in] != kResidentDupNoSlot && offsets[out] == kResidentDupNoSlot;
}

}  // namespace strata::core
