// STRATA_RESIDENT_CLEAN (default off): the write-behind cleaner of the resident RAM mode (move-strategies simulator, idea S4).
//
// In the resident RAM mode an adaptive swap whose evicted expert `out` has no slot in the RAM copy pays a D2H copy back (85 us at 2 MB) and a
// host memcpy commit (170 us) while the window waits (STRATA_RESIDENT_DUP keeps clean duplicates chosen once; STRATA_RESIDENT_SPARE takes a spare
// slot at the swap, which still pays the D2H inside the round).  Weights are read-only, so the D2H can be done EARLIER, off the critical path:
// in a window where the tier does not post swaps, while the copy engine / PCIe is otherwise idle (the GPU window and the CPU phase), the
// cleaner copies the COLDEST GPU-cached experts that have no RAM slot (the unclean ones) into spare slots of the RAM copy on its own
// low-priority stream.  When the copy has landed (an event, waited for before the next tier round can touch any slot), the spare slot is
// assigned to the expert exactly as stage_spare's commit does (assign_spare_slot), without an in/out swap: the expert is a clean duplicate, and a
// later eviction of it is a clean drop (one H2D, nothing copied back).
//
// Pure and header-only: the switches, the candidate choice and the counters; the ownership model is FileExpertSource's (clean_assign) and the
// host test tests/core/resident_clean_test.cpp.  Placement only: which experts the GPU or CPU computes never changes a token.
//
//   STRATA_RESIDENT_CLEAN=<n>|auto  at most n cleans a window (auto: 4); unset / 0 / off: off
//   STRATA_RESIDENT_CLEAN_OVERLAP=1 also clean in windows that carry a tier round (default off: such windows are skipped).  The tier posts its round
//                                   AFTER the window, so the clean copies (started at the window start, ~0.3 ms) are long done before its burst; the
//                                   round's job waits for the clean event before its first copy (a candidate is a likely victim: its slot must not be
//                                   overwritten while it is read).  Without it a tier that posts a round every window (--adapt-every 1) never cleans.
//   STRATA_RESIDENT_CLEAN_SLOTS=<n> the budget in spare slots the cleaner may take for good (default 1500); with STRATA_RESIDENT_SPARE off the
//                                   RAM copy gets its own pool of that many slots (the same spare-RAM rule, reserve >= 4 GiB)
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "strata/core/resident_dup.hpp"

namespace strata::core {

inline constexpr int kResidentCleanAuto = 4;           // `auto`: cleans a window
inline constexpr int kResidentCleanMaxPerWindow = 64;  // a larger request is cut to this
inline constexpr uint64_t kResidentCleanDefaultSlots = 1500;
inline constexpr uint64_t kResidentCleanMaxSlots = 1000000;

struct ResidentCleanSpec {
    bool on = false;
    bool automatic = false;
    int per_window = 0;   // K: the most cleans one window starts
    bool overlap = false; // STRATA_RESIDENT_CLEAN_OVERLAP: also in windows that carry a tier round
};

/// STRATA_RESIDENT_CLEAN_OVERLAP: "1" / "on" / "true" / "yes": on; anything else (unset, empty, 0, off, mistyped): off.
inline bool parse_resident_clean_overlap(const char* v) {
    if (v == nullptr || v[0] == '\0') return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "yes") == 0;
}

/// "" / unset / 0 / off: off.  "auto": K = kResidentCleanAuto.  "<n>" (a whole number >= 1): K = n, cut to kResidentCleanMaxPerWindow.  Anything
/// else (negative, fractional, text): off (a mistyped switch changes nothing).
inline ResidentCleanSpec parse_resident_clean(const char* v) {
    ResidentCleanSpec s;
    if (v == nullptr || v[0] == '\0') return s;
    if (std::strcmp(v, "auto") == 0) { s.on = true; s.automatic = true; s.per_window = kResidentCleanAuto; return s; }
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || n < 1) return s;
    s.on = true;
    s.per_window = (int) std::min<long>(n, kResidentCleanMaxPerWindow);
    return s;
}

/// The slot budget: unset / empty / mistyped / 0: kResidentCleanDefaultSlots; a whole number >= 1: that many (cut to kResidentCleanMaxSlots).
inline uint64_t parse_resident_clean_slots(const char* v) {
    if (v == nullptr || v[0] == '\0') return kResidentCleanDefaultSlots;
    char* end = nullptr;
    const long long n = std::strtoll(v, &end, 10);
    if (end == v || *end != '\0' || n < 1) return kResidentCleanDefaultSlots;
    return (uint64_t) std::min<long long>(n, (long long) kResidentCleanMaxSlots);
}

/// The spare-slot spec the RAM copy plans with: STRATA_RESIDENT_SPARE's when it is on (the cleaner then takes from the same pool), else, with the
/// cleaner on, `clean_slots` slots (the same grammar as "<n>n": a count still bounded by the spare RAM rule), else off.
inline ResidentDupSpec resident_spare_spec_with_clean(const char* spare_env, const ResidentCleanSpec& clean, uint64_t clean_slots) {
    ResidentDupSpec s = parse_resident_spare(spare_env);
    if (s.on || !clean.on) return s;
    s.on = true;
    s.by_count = true;
    s.count = std::max<uint64_t>(1, clean_slots);
    return s;
}

/// The cleans this window may start: the window must not carry a tier round (the round's D2H / H2D burst must not overlap a clean; with
/// spec.overlap it may: see STRATA_RESIDENT_CLEAN_OVERLAP), no round of the tier may be in flight or staged, no clean may still be in flight (the last one is finalised first), and the budget must not be spent.
/// `slots_left` = min(budget, free pool slots) - cleans so far.  Returns 0..K.
inline int resident_clean_allowance(const ResidentCleanSpec& s, bool tier_round_this_window, bool tier_busy, bool clean_in_flight,
                                    int64_t slots_left) {
    if (!s.on || (tier_round_this_window && !s.overlap) || tier_busy || clean_in_flight || slots_left <= 0) return 0;
    return (int) std::min<int64_t>(s.per_window, slots_left);
}

struct ResidentCleanCand {
    size_t index;   // layer * n_expert + expert
    float score;    // the tier's usage count (ascending = colder)
};

/// The `k` coldest eligible experts: usage ascending, ties by the HIGHER index first (the same deterministic order as order_resident_dup: no two
/// candidates compare equal).  `eligible(index)` = held by the GPU cache, no RAM slot, not protected (just admitted by the tier), no clean pending.
/// Cost O(n) per call (one pass and a partial sort of the k best), n = layers x experts.
template <class Eligible>
inline std::vector<ResidentCleanCand> pick_clean_candidates(const std::vector<float>& usage, Eligible eligible, size_t k) {
    std::vector<ResidentCleanCand> best;
    if (k == 0) return best;
    const auto colder = [](const ResidentCleanCand& a, const ResidentCleanCand& b) {
        if (a.score != b.score) return a.score < b.score;
        return a.index > b.index;
    };
    best.reserve(k + 1);
    for (size_t i = 0; i < usage.size(); ++i) {
        if (!eligible(i)) continue;
        const ResidentCleanCand c{i, usage[i]};
        if (best.size() == k && !colder(c, best.back())) continue;
        best.insert(std::upper_bound(best.begin(), best.end(), c, colder), c);
        if (best.size() > k) best.pop_back();
    }
    return best;
}

/// Counters of one run (the proof line): slots in the pool, cleans completed, drops of cleaned victims, windows skipped because the tier was busy.
struct ResidentCleanStats {
    int64_t cleans = 0;          // completed: the spare slot was assigned
    int64_t started = 0;         // D2H copies issued
    int64_t cancelled = 0;       // issued but not assigned (the expert gained a slot meanwhile, a tier round was staged, the async tier started)
    int64_t skipped_busy = 0;    // windows in which the cleaner had work but the tier round / swap burst was due or in flight
    int64_t waits = 0;           // finalisations that had to wait for the copy (it was not done at the window start)
    int64_t waits_round = 0;     // tier rounds that found a clean in flight and waited for its event before their first copy
};

/// The summary line (generate summary, serve stderr).  `drops` = swaps whose clean victim had been cleaned by the cleaner.
inline int format_resident_clean_line(char* buf, size_t n, int64_t slots, const ResidentCleanStats& st, int64_t drops) {
    return std::snprintf(buf, n, "resident clean: %lld slots, %lld cleans, %lld drops of cleaned victims, %lld skipped (busy)",
                         (long long) slots, (long long) st.cleans, (long long) drops, (long long) st.skipped_busy);
}

}  // namespace strata::core
