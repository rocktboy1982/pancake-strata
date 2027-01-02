// src/spec/draft_cost_fit_test.cpp - STRATA_DRAFT_COST_FIT (spec/draft_cost_fit.hpp) against fixed lengths and the older rules.
//
// A simulated engine: a window of T rows takes a known time (flat, linear, saturating, stepped, drifting, noisy with stalls), the
// drafts hold with a known chance that the draft layer's own probability overstates, and sure and unsure text alternate.  The rule sees only
// what the engine would see.  It must come within 3 % of the best fixed length and lose at most 1 % to the older rules (min-p; the
// STRATA_SPEC_COST chain).  Then: lookup windows, off = untouched, fixed costs win, never stuck, and the time of one decision.
#include "strata/spec/draft_policy.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>

using strata::spec::DraftPolicy;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-78s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
constexpr int kCap = 8;
constexpr int64_t kTokens = 40000;

double uni(uint64_t a, uint64_t b) {   // a fixed random number of (a, b): every rule reads the same text
    uint64_t x = a * 0x9E3779B97F4A7C15ull + b * 0xC2B2AE3D27D4EB4Full + 0x165667B19E3779F9ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return (double) ((x ^ (x >> 31)) >> 11) * (1.0 / 9007199254740992.0);
}
// draft j behind position `pos`: the probability the draft layer states, and whether it holds
float stated(int64_t pos, int j) {
    const bool sure = (pos / 400) % 2 == 1;
    const double u = uni((uint64_t) pos, (uint64_t) j);
    return (float) std::clamp(sure ? 1.0 - 0.35 * u * u : 0.05 + 0.95 * u, 0.01, 0.999);
}
bool holds(int64_t pos, int j) { return uni((uint64_t) pos, 100 + (uint64_t) j) < 0.9 * std::pow((double) stated(pos, j), 1.3); }

using Cost = std::function<double(int t, int64_t pos)>;
double saturating(double a, double b, double r, int t) { return a + b * (1.0 - std::pow(1.0 - r, t)) / r; }
double noisy(double ms, int64_t pos) {
    ms *= 0.9 + 0.2 * uni((uint64_t) pos, 900);
    return uni((uint64_t) pos, 901) < 0.01 ? ms * 8.0 : ms;   // one window in 100 stalls
}

enum class Rule { fixed, min_p, chain };
/// Tokens per second of a whole text.  fit: STRATA_DRAFT_COST_FIT on top of the older rule.
double run(const Cost& cost, Rule rule, int fixed_t, bool fit, std::string* text = nullptr) {
    constexpr float kMinP = 0.5f;
    DraftPolicy p(kCap);
    p.set_cost_fit(fit);
    p.set_robust(rule == Rule::chain);
    DraftPolicy::ChainState st;
    float pr[kCap] = {};
    int n = 0;
    const auto draft = [&](int64_t pos) {   // the drafts of the window at `pos`, computed at the end of the round before it
        std::fill(pr, pr + kCap, 0.0f);
        n = 0;
        const float floor = rule == Rule::min_p ? p.draft_floor(kMinP) : 0.0f;
        const int most = (rule == Rule::fixed ? fixed_t : kCap) - 1;
        for (bool go = most > 0; go && n < most;) {
            pr[n] = stated(pos, n);
            go = rule == Rule::chain ? p.keep_draft(st, n, pr[n], kCap) : pr[n] >= floor;
            ++n;
        }
    };
    double ms = 0.0;
    int64_t pos = 0;
    draft(pos);
    while (pos < kTokens) {
        int t = 1;
        if (rule == Rule::fixed) t = fixed_t;
        else if (rule == Rule::chain) t = st.best_rows;
        else while (t < kCap && pr[t - 1] >= kMinP) ++t;
        t = p.fit_window(t, kCap, pr);
        int a = 0;
        while (a < t - 1 && holds(pos, a)) ++a;
        const double check_ms = cost(t, pos);
        float used[kCap];
        std::copy(pr, pr + kCap, used);
        pos += a + 1;
        draft(pos);
        const double took = check_ms + 0.4 * n;   // as the engine times a round: the check and the next window's drafts
        if (rule == Rule::chain || fit) p.observe_probs(used, t - 1, a);
        p.observe(false, t, a, 0, took);
        ms += took;
    }
    if (text != nullptr) *text = p.fit().text();
    return 1000.0 * (double) pos / ms;
}
}  // namespace

int main() {
    std::printf("draft_cost_fit_test\n");
    const struct { const char* name; Cost cost; } cases[] = {
        {"flat", [](int, int64_t) { return 30.0; }},
        {"linear, steep", [](int t, int64_t) { return 9.0 + 10.5 * t; }},
        {"linear, gentle", [](int t, int64_t) { return 20.0 + 2.5 * t; }},
        {"saturating", [](int t, int64_t) { return saturating(10.0, 14.0, 0.30, t); }},
        {"stepped", [](int t, int64_t) { return t <= 1 ? 20.0 : t <= 4 ? 27.0 : 27.0 + 9.0 * (t - 4); }},
        {"drifting", [](int t, int64_t pos) {
             const double x = std::min(1.0, (double) pos / (0.6 * (double) kTokens));
             return saturating(12.0, 16.0 - 13.0 * x, 0.10, t); }},
        {"steep, noise and stalls", [](int t, int64_t pos) { return noisy(9.0 + 10.5 * t, pos); }},
        {"saturating, noise and stalls", [](int t, int64_t pos) { return noisy(saturating(10.0, 14.0, 0.30, t), pos); }},
    };
    std::printf("  tokens/s                       best fixed    min-p   +fit   chain   +fit\n");
    for (const auto& c : cases) {
        double best = 0.0;
        int at = 1;
        for (int t = 1; t <= kCap; ++t) {
            const double v = run(c.cost, Rule::fixed, t, false);
            if (v > best) { best = v; at = t; }
        }
        std::string text;
        const double m0 = run(c.cost, Rule::min_p, 0, false), m1 = run(c.cost, Rule::min_p, 0, true, &text);
        const double k0 = run(c.cost, Rule::chain, 0, false), k1 = run(c.cost, Rule::chain, 0, true);
        std::printf("  %-30s %6.1f (T%d) %6.1f %6.1f  %6.1f %6.1f\n      %s\n", c.name, best, at, m0, m1, k0, k1, text.c_str());
        check(m1 >= 0.97 * best && k1 >= 0.97 * best, "within 3 % of the best fixed length");
        check(m1 >= 0.99 * m0 && k1 >= 0.99 * k0, "at most 1 % behind the older rules");
    }
    {   // lookup windows: proposals of 15 tokens; long matches hold, short ones mostly do not
        const auto lookup = [&](bool fit, const Cost& cost) {
            DraftPolicy p(16);
            p.set_cost_fit(fit);
            double ms = 0.0;
            int64_t pos = 0;
            while (pos < kTokens) {
                const bool copy = (pos / 500) % 2 == 1;
                const int match = copy ? 30 : 4;
                int t = p.fit_window(1, 1, nullptr);
                const DraftPolicy::Pick k = p.choose(t, 15, match);
                if (k.lookup) t = k.t;
                int a = 0;
                while (a < t - 1 && uni((uint64_t) pos, 300 + (uint64_t) a) < (copy ? 0.95 : 0.35)) ++a;
                const double took = cost(t, pos);
                p.observe(k.lookup, t, a, match, took);
                ms += took;
                pos += a + 1;
            }
            return 1000.0 * (double) pos / ms;
        };
        for (const auto& c : {cases[1], cases[3], cases[7]}) {
            const double old_v = lookup(false, c.cost), new_v = lookup(true, c.cost);
            std::printf("  lookup, %-28s older rule %6.1f  +fit %6.1f\n", c.name, old_v, new_v);
            check(new_v >= 0.99 * old_v, "lookup windows: at most 1 % behind the older rule");
        }
    }
    {   // off, still learning, fixed costs: the older rule's choice comes back untouched
        const float pr[kCap] = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.0f};
        DraftPolicy p(kCap);
        p.set_cost_fit(false);
        for (int i = 0; i < 200; ++i) p.observe(false, 2 + i % 3, 1, 0, 30.0);
        check(p.fit_window(3, kCap, pr) == 3 && p.draft_floor(0.5f) == 0.5f && p.fit().windows() == 0, "off: nothing is learned or changed");
        DraftPolicy q(kCap);
        q.set_cost_fit(true);
        check(q.fit_window(3, kCap, pr) == 3 && q.draft_floor(0.5f) == 0.5f, "no data: the older rule decides");
        for (int i = 0; i < 200; ++i) q.observe(false, 2 + i % 3, 1, 0, 30.0);
        check(q.fit_window(3, kCap, pr) == kCap, "a flat cost: every draft is checked");
        const double table[kCap] = {20, 30, 40, 50, 60, 70, 80, 90};
        q.set_fixed_costs(table, kCap);
        check(q.fit_window(3, kCap, pr) == 3 && q.draft_floor(0.5f) == 0.5f, "fixed costs: the fit is out of use");
    }
    {   // never stuck: steep for a long time, then flat
        const float pr[kCap] = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.0f};
        DraftPolicy p(kCap);
        p.set_cost_fit(true);
        int t = 1;
        for (int i = 0; i < 3000; ++i) { t = p.fit_window(2, kCap, pr); p.observe(false, t, t - 1, 0, 5.0 + 60.0 * t); }
        int rounds = 0, in_a_row = 0;
        for (; rounds < 2000 && in_a_row < 5; ++rounds) {
            t = p.fit_window(2, kCap, pr);
            in_a_row = t == kCap ? in_a_row + 1 : 0;
            p.observe(false, t, t - 1, 0, 65.0);
        }
        std::printf("  flat after steep: the full window after %d windows\n", rounds);
        check(rounds < 600, "a cost that turns flat is found");
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20000; ++i) { t = p.fit_window(2, kCap, pr); (void) p.draft_floor(0.5f); p.observe(false, t, t - 1, 0, 65.0); }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20000.0;
        std::printf("  one window's work: %.2f us\n", us);
        check(us < 50.0, "one window's work is below 50 us");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
