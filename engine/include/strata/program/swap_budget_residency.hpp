#pragma once
// swap_budget_residency.hpp - STRATA_SWAP_BUDGET_RESIDENCY=1 (LEADS.md Part S row S8, default off).  v0.2.23 has a fixed swaps-per-round budget
// (--adapt-swaps) and no SwapBudget class (the old line's online STRATA_ADAPT_SWAPS_AUTO hill climb is not in this tree), so this header is the
// S8 schedule alone plus a small ResidencyBudget the two adapt() lambdas of src/program/generate.cpp ask for the cap of a round.
// Unset: ResidencyBudget::from_env returns an object that is off, swaps(n) returns n, and round / observe do nothing.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::program {

// STRATA_SWAP_BUDGET_RESIDENCY=1 (LEADS.md Part S row S8, default off): a residency-gated swap budget.  radiance (hcharbonnier's
// journal W40c, W7900 gfx1100) swaps 64 experts a step until the experts of 60% of the moveable bytes are resident and a broad
// histogram pass (4,096 selections) has run, then 16 for 512 steps: -21% link bytes per token (537 to 423 MiB), decode -1.75%,
// bit-identical text; a global 16 was +6.3% worse at 92 tokens.  Ours were fixed budgets (T-199 x160, T-248 16 / 64 / 96,
// T-428 offline, T-827 16 / 64) and the online hill climb (T-221, STRATA_ADAPT_SWAPS_AUTO); a schedule keyed to residency was not tried.
// This is the schedule, pure (no engine types), so a ctest covers it:
//   fill : `hi` swaps a round (64);
//   hold : once the resident share >= `gate` AND `sel_min` selections were seen, `lo` swaps (16) for `hold_steps` decode
//          steps (512 windows); when they run out: still resident >= gate -> hold again, else back to fill.
// Two readings of ours, not in the lead's text (unverified against radiance's code): the "resident share" is the share of the
// routing mass (the usage counts) whose expert is resident now, the hit share, because our cache starts full (the profile
// fills it) while radiance fills its cache from empty, so a bytes share would not move here; and what follows the 512 steps is
// the renewal above.  The gate is STRATA_SWAP_BUDGET_RESIDENCY_GATE (default 0.60).  Placement only: the same experts compute.
class ResidencySchedule {
public:
    ResidencySchedule() = default;
    ResidencySchedule(int hi, int lo, double gate, int64_t sel_min, int64_t hold_steps)
        : hi_(hi < 1 ? 1 : hi), lo_(lo < 1 ? 1 : (lo > hi_ ? hi_ : lo)), gate_(gate), sel_min_(sel_min), hold_steps_(hold_steps < 1 ? 1 : hold_steps) {}
    int budget() const { return hold_ > 0 ? lo_ : hi_; }
    bool holding() const { return hold_ > 0; }
    int64_t holds() const { return holds_; }          ///< times a hold started or was renewed
    int64_t selections() const { return sel_; }
    double gate() const { return gate_; }
    /// One adaptive round: `windows` decode steps passed, `share` is the resident share of the routing mass now (0..1),
    /// `new_selections` the routed expert picks seen since the last round.
    void round(int windows, double share, int64_t new_selections) {
        if (new_selections > 0) sel_ += new_selections;
        if (windows < 1) windows = 1;
        if (hold_ > 0) {
            hold_ -= windows;
            if (hold_ <= 0) {
                hold_ = 0;
                if (share >= gate_) { hold_ = hold_steps_; ++holds_; }   // still resident: hold again, else fill
            }
            return;
        }
        if (share >= gate_ && sel_ >= sel_min_) { hold_ = hold_steps_; ++holds_; }
    }
private:
    int hi_ = 64, lo_ = 16;
    double gate_ = 0.60;
    int64_t sel_min_ = 4096, hold_steps_ = 512;
    int64_t hold_ = 0, holds_ = 0, sel_ = 0;
};

/// The resident share of the routing mass: sum of usage[i] over the experts resident now (host_res[i] >= 0) over the sum
/// of all usage[i] > 0; 0 when nothing was routed.  `usage` and `host_res` are indexed layer * n_expert + expert.
inline double resident_mass_share(const float* usage, const int32_t* host_res, size_t n) {
    double tot = 0.0, res = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double u = usage[i];
        if (!(u > 0.0)) continue;   // (also drops NaN)
        tot += u;
        if (host_res[i] >= 0) res += u;
    }
    return tot > 0.0 ? res / tot : 0.0;
}

/// STRATA_SWAP_BUDGET_RESIDENCY: only the text "1" switches it on (default off).
inline bool swap_budget_residency_parse(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }
/// STRATA_SWAP_BUDGET_RESIDENCY_GATE: a number in (0, 1], else the default 0.60.
inline double swap_budget_gate_parse(const char* v) {
    if (v == nullptr || v[0] == '\0') return 0.60;
    char* end = nullptr;
    const double d = std::strtod(v, &end);
    return (end == v || *end != '\0' || !(d > 0.0) || d > 1.0) ? 0.60 : d;
}

/// The cap the adaptive tier uses for one round.  Off (switch unset): `fallback` (--adapt-swaps), always.  On: the schedule's budget
/// (64 while filling, 16 while holding), never above `fallback`.
class ResidencyBudget {
public:
    /// `hi_cap`: the exchange buffers hold this many swaps (the tier's --adapt-swaps); `sel_per_window`: routed expert picks of one decode
    /// window at least (layers x experts used per token), the unit of the schedule's histogram pass.
    static ResidencyBudget from_env(int hi_cap, int64_t sel_per_window) {
        ResidencyBudget b;
        if (!swap_budget_residency_parse(std::getenv("STRATA_SWAP_BUDGET_RESIDENCY"))) return b;
        b.on_ = true;
        b.sel_per_window_ = std::max<int64_t>(1, sel_per_window);
        b.res_ = ResidencySchedule(std::min(64, std::max(1, hi_cap)), 16, swap_budget_gate_parse(std::getenv("STRATA_SWAP_BUDGET_RESIDENCY_GATE")),
                                   4096, 512);
        std::fprintf(stderr, "strata serve: STRATA_SWAP_BUDGET_RESIDENCY: %d swaps a round until %.0f%% of the routing mass is resident and "
                             "4096 selections ran, then 16 for 512 steps\n", std::min(64, std::max(1, hi_cap)), 100.0 * b.res_.gate());
        return b;
    }
    bool on() const { return on_; }
    bool residency_on() const { return on_; }
    int swaps(int fallback) const { return on_ ? std::min(fallback, res_.budget()) : fallback; }
    int swaps() const { return res_.budget(); }
    const ResidencySchedule& residency() const { return res_; }
    /// The resident share of the routing mass, read by the engine before `round` (no-op unless the switch is on).
    void observe_residency(const float* usage, const int32_t* host_res, size_t n) {
        if (!on_) return;
        share_ = resident_mass_share(usage, host_res, n);
    }
    /// One adaptive round passed, covering `windows` decode windows.
    void round(int windows) {
        if (!on_) return;
        const bool was = res_.holding();
        res_.round(windows, share_, (int64_t) std::max(1, windows) * sel_per_window_);
        if (res_.holding() != was)
            std::fprintf(stderr, "strata serve: STRATA_SWAP_BUDGET_RESIDENCY: %s (resident share %.3f, %lld selections), %d swaps a round\n",
                         res_.holding() ? "hold" : "fill", share_, (long long) res_.selections(), res_.budget());
    }

private:
    bool on_ = false;
    ResidencySchedule res_;
    double share_ = 0.0;
    int64_t sel_per_window_ = 1;
};

}  // namespace strata::program
