// --draft-rule route (with --draft auto: both drafters resident, a request picks one): the rule that chooses the drafter of a request that carries no draft= key.
// Pure: no GPU, no environment read here (tests/program/draft_route_test.cpp).
//
// Why a rule of its own beside `learn`: `learn` keys its statistics on the app's system prompt alone, so one app that sends both short answers and long
// documents shares one table, and it starts from DFlash2 whatever the request.  The box's two drafters win different regimes (MTP +7.7 / +4.3 percent on the 32K / 64K
// long decodes, DFlash2 ahead on short answers: TEST_LEDGER.md T-1900 reading of s961 / s535b), and the window of DFlash2 is the last 2,047 positions, so the first
// guess is by the size of the prompt, and the statistics are kept per size bucket.  A drafter only proposes tokens (the verify window decides each one), so the
// choice never changes what is accepted; it changes the speed.
//
// Documentation only: the size classes here (4K / 16K / 48K, the last is 49152) share their top boundary with the stack's context gates (core/ctx_gate.hpp,
// STRATA_STACK_LONG_CTX=49152 in spec 1031).  The two are independent: this rule picks the drafter by the prompt size, the gates switch a stack member off by the
// request position.  Nothing here reads or sets a gate.
#pragma once

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <string>

namespace strata::program::draft_route {

/// Prompt size classes: 0 under 4K tokens, 1 under 16K, 2 under 48K, 3 above.
inline int size_bucket(int64_t prompt_tokens) {
    return prompt_tokens < 4096 ? 0 : prompt_tokens < 16384 ? 1 : prompt_tokens < 49152 ? 2 : 3;
}

/// What a request of this class is given before any request of the class was measured: the MTP from the 16K class up, DFlash2 below.
inline bool prior_df2(int bucket) { return bucket < 2; }

/// The default token threshold of the prior: prompts under it start on DFlash2, from it up on the MTP (the same as prior_df2 of the size classes).
inline constexpr int64_t kMtpMinDefault = 16384;

/// The prior by the prompt's own size against a threshold (STRATA_DRAFT_ROUTE_MTP_MIN, read by the caller): with the default it equals prior_df2(size_bucket(n)).
inline bool prior_df2_by_size(int64_t prompt_tokens, int64_t mtp_min) { return prompt_tokens < mtp_min; }

/// Decode tok/s of finished requests of one (app, size class), [1] = DFlash2, [0] = MTP; reqs counts the choices made.
struct Stats {
    double tps[2] = {0, 0};
    int n[2] = {0, 0};
    int64_t reqs = 0;
};

struct Decision {
    bool df2 = true;
    std::string reason;
};

/// The choice for the next request of the class.  Until each drafter has two samples the prior's drafter is used, then the other one is tried until it has two;
/// after that the faster wins (the prior's drafter unless the other is ahead by more than 1 percent), and the other is tried every 6th request when they are
/// within 4 percent, every 12th otherwise, so a changed regime is noticed.  `r` is the request's number in the class (Stats::reqs before the increment).
/// `prior_override`: -1 = the size class's prior (prior_df2), 1 = DFlash2 is the prior, 0 = the MTP is (prior_df2_by_size with a threshold of the caller's).
inline Decision choose(const Stats& b, int bucket, int64_t r, int prior_override = -1) {
    Decision d;
    const bool prior = prior_override < 0 ? prior_df2(bucket) : prior_override != 0;
    const int pi = prior ? 1 : 0, oi = prior ? 0 : 1;
    char buf[160];
    if (b.n[pi] < 2) {
        d.df2 = prior;
        d.reason = std::string("first requests of this size class: ") + (prior ? "short and medium prompts start on DFlash2" : "long prompts start on the MTP");
    } else if (b.n[oi] < 2) {
        d.df2 = !prior;
        d.reason = "trying the other drafter for this size class";
    } else {
        const bool prior_better = b.tps[pi] >= 0.99 * b.tps[oi];
        const bool close = std::fabs(b.tps[1] / b.tps[0] - 1.0) < 0.04;
        const int every = close ? 6 : 12;
        const bool explore = r % every == every - 1;
        const bool pick_prior = explore ? !prior_better : prior_better;
        d.df2 = pick_prior ? prior : !prior;
        std::snprintf(buf, sizeof buf, "%s: DFlash2 %.1f against MTP %.1f tok/s over %d and %d requests", explore ? "exploring" : "learned", b.tps[1], b.tps[0], b.n[1], b.n[0]);
        d.reason = buf;
    }
    return d;
}

/// Record a finished request's decode speed (the engine's own smoothing: 0.65 old + 0.35 new, the first sample as it is).
inline void record(Stats& b, bool df2, double tps) {
    const int w = df2 ? 1 : 0;
    b.tps[w] = b.n[w] == 0 ? tps : 0.65 * b.tps[w] + 0.35 * tps;
    ++b.n[w];
}

}  // namespace strata::program::draft_route
