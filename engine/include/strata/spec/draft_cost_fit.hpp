// include/strata/spec/draft_cost_fit.hpp - STRATA_DRAFT_COST_FIT=1: how long a window pays, learned from the windows that ran.
//
// With experts in RAM the time of a window follows the number of DIFFERENT experts its rows need.  If a row needs a share r of
// them, T rows need g(T) = (1 - (1 - r)^T) / r times as many as one row (neighbours share), so the time of a window is modelled as
//
//   c(T) = a + b g(T)        r = 0: a straight line; r large: flat after a few rows; b = 0: a flat cost
//
// by least squares that forget old windows, one fit per r of a small grid; the r with the smallest error counts.  A size with
// measurements of its own is pulled from the curve to its own mean, the more the less the curve explains the sizes.  The length is the T with the largest
//
//   E(T) - price c(T)        E = expected tokens, price = tokens per ms this text gives at the moment
//
// which maximises the tokens per second of the stretch of text (renewal reward), not of one window.  Only the number of drafts changes; the
// verifier decides every token.  Header only, CPU only, fixed arrays, no allocation.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

namespace strata::spec {

class DraftCostFit {
public:
    static constexpr int kMaxT = 64;
    static constexpr int kShapes = 6;
    static constexpr double kForget = 1.0 - 1.0 / 640.0;   ///< weight of the past at each window
    static constexpr int kWarm = 24;                       ///< windows before the fit decides
    static constexpr double kPriceForget = 1.0 - 1.0 / 24.0;   ///< the price follows the text: sure and unsure stretches change faster than costs
    static constexpr double kPoolMin = 1.0, kPoolMax = 16.0;   ///< a size's own mean counts n / (n + pool); the pool is small where the curve misfits
    static constexpr double kSide = 1.5;                   ///< less weight than this above / below the chosen size: try that side
    static constexpr int kProbeGap = 24, kProbeGapWarm = 8;   ///< ... at most once in so many windows

    void set_on(bool on) { on_ = on; }
    bool on() const { return on_; }
    /// Enough windows, of two sizes at least: before that the caller's own rule decides.
    bool ready() const { return on_ && ready_; }
    double cost(int t) const { return c_[(size_t) std::clamp(t, 1, kMaxT)]; }
    /// Expected tokens per ms of the last windows chosen (until there are some: the tokens and times seen).
    double price() const { return pc_ > 0.0 ? pe_ / pc_ : sy_ > 0.0 ? tok_ / sy_ : 0.0; }
    /// The longest window the curve may be trusted for.
    int reach() const { return std::min(kMaxT, 2 * std::max(1, top_)); }

    /// A window of `t` rows took `ms` and gave `tokens`.
    void observe(int t, double ms, double tokens) {
        if (!on_ || !(ms > 0.0) || !std::isfinite(ms)) return;
        t = std::clamp(t, 1, kMaxT);
        if (!(seen_ >> (t - 1) & 1ull)) {   // a size's first window may capture its graph: not a measurement
            seen_ |= 1ull << (t - 1);
            return;
        }
        if (ready_) {   // a stall is clipped; a lasting change widens err_, and the clip with it
            const double pred = cost(t), lim = std::max(0.25, 4.0 * err_);
            const double rel = std::clamp(ms / pred - 1.0, -std::min(lim, 0.9), lim);
            err_ += 0.1 * (std::fabs(rel) - err_);
            ms = pred * (1.0 + rel);
        } else if (w_ > 0.0) {
            ms = std::min(ms, 3.0 * sy_ / w_);
        }
        const auto& g = shape();
        w_ = kForget * w_ + 1.0;
        sy_ = kForget * sy_ + ms;
        syy_ = kForget * syy_ + ms * ms;
        tok_ = kForget * tok_ + tokens;
        for (size_t i = 0; i < kShapes; ++i) {
            const double x = g[i][(size_t) t];
            sx_[i] = kForget * sx_[i] + x;
            sxx_[i] = kForget * sxx_[i] + x * x;
            sxy_[i] = kForget * sxy_[i] + x * ms;
        }
        for (size_t u = 1; u <= kMaxT; ++u) { n_[u] *= kForget; m_[u] *= kForget; }
        n_[(size_t) t] += 1.0;
        m_[(size_t) t] += ms;
        ++windows_;
        refit();
    }

    /// The rows of a window whose drafts are at hand: `old_t` = the older rule's choice, `avail` = 1 + the drafts computed,
    /// `cap` = the widest window, rate(j) = the chance that draft j holds when the ones before it do.
    template <class Rate>
    int window(int old_t, int avail, int cap, Rate&& rate) {
        avail = std::clamp(avail, 1, kMaxT);
        old_t = std::clamp(old_t, 1, avail);
        int t = old_t;
        if (ready()) {
            const double pr = price();
            const int end = std::min(avail, std::max(reach(), old_t));
            double e = 1.0, q = 1.0, best = 1.0 - pr * cost(1);
            double best_e = 1.0, best_q = 1.0;
            t = 1;
            for (int u = 2; u <= end; ++u) {
                q *= rate(u - 2);
                e += q;
                const double v = e - pr * cost(u);
                if (v > best) { best = v; best_e = e; best_q = q; t = u; }
            }
            chose(t, best_e, best_q);
        }
        t = probe(t, avail, cap);
        count(old_t, t);
        return t;
    }

    /// One row more or less than `t` when that side has hardly been measured lately, at most once in kProbeGap windows; else `t`.
    int probe(int t, int avail, int cap) {
        if (!probe_due()) { ++since_; return t; }
        double above = 0.0, below = 0.0;
        for (int u = 1; u <= kMaxT; ++u) (u < t ? below : above) += u == t ? 0.0 : n_[(size_t) u];
        int to = t;
        if (above < kSide && t < avail) to = t + 1;
        else if (below < kSide && t > 1) to = t - 1;
        if (to != t) ++probes_;
        const bool ask = to == t && above < kSide && avail < cap && !want_more_;   // asked once: a sure draft may not come
        if (to != t || want_more_) since_ = 0;
        want_more_ = ask;
        return to;
    }
    /// The side above is unmeasured and the last window had no draft left to try it: the next chain should go on a little longer.
    bool want_more() const { return on_ && want_more_; }
    /// A chain holds with chance `q` up to its `t` rows: do one or two more drafts pay, each holding with chance `a`?
    bool pays(int t, double q, double a) const {
        const double pr = price(), c = cost(t);
        return q * a > pr * (cost(t + 1) - c) || q * a * (1.0 + a) > pr * (cost(t + 2) - c);
    }
    /// The same question at the end of the last windows' usual chain.
    bool pays_usually(double a) const { return pw_ > 0.0 && pays(std::max(1, (int) std::lround(pt_ / pw_)), pq_ / pw_, a); }
    /// A window of `t` rows was chosen: `e` tokens expected, all drafts hold with chance `q`.  The price follows.
    void chose(int t, double e, double q) {
        pe_ = kPriceForget * pe_ + e;
        pc_ = kPriceForget * pc_ + cost(t);
        pt_ = kPriceForget * pt_ + t;
        pq_ = kPriceForget * pq_ + q;
        pw_ = kPriceForget * pw_ + 1.0;
    }
    void count(int old_t, int t) {
        ++chosen_;
        longer_ += t > old_t;
        shorter_ += t < old_t;
        sum_old_ += old_t;
        sum_new_ += t;
    }
    int64_t windows() const { return windows_; }
    int64_t probes() const { return probes_; }
    /// "812 choices, 120 longer and 300 shorter than the older rule, mean rows 3.40 (older rule 2.90), 12 probes; ms T1 20.1 T2 ..".
    std::string text() const {
        char b[240];
        const double n = (double) std::max<int64_t>(1, chosen_);
        std::snprintf(b, sizeof b, "%lld choices, %lld longer and %lld shorter than the older rule, mean rows %.2f (older rule %.2f), %lld probes; ",
                      (long long) chosen_, (long long) longer_, (long long) shorter_, (double) sum_new_ / n, (double) sum_old_ / n, (long long) probes_);
        std::string s = b;
        if (!ready()) return s + "still learning, the older rule decides";
        s += "ms";
        for (int t = 1; t <= std::min(kMaxT, std::max(2, top_)); ++t) {
            std::snprintf(b, sizeof b, " T%d %.2f", t, cost(t));
            s += b;
        }
        return s;
    }

private:
    using Shape = std::array<std::array<double, kMaxT + 1>, kShapes>;
    static const Shape& shape() {
        static const Shape g = [] {
            constexpr double r[kShapes] = {0.0, 0.05, 0.12, 0.25, 0.45, 0.70};
            Shape s{};
            for (size_t i = 0; i < kShapes; ++i)
                for (size_t t = 1; t <= kMaxT; ++t) s[i][t] = r[i] > 0.0 ? (1.0 - std::pow(1.0 - r[i], (double) t)) / r[i] : (double) t;
            return s;
        }();
        return g;
    }
    bool probe_due() const { return on_ && since_ >= (ready_ ? kProbeGap : kProbeGapWarm); }

    void refit() {
        int sizes = 0;
        top_ = 0;
        for (int t = 1; t <= kMaxT; ++t) {
            sizes += n_[(size_t) t] >= 1.0;
            if (n_[(size_t) t] >= 0.5) top_ = t;
        }
        ready_ = windows_ >= kWarm && sizes >= 2;
        if (!ready_) return;
        double best = 0.0, a = sy_ / w_, b = 0.0;
        size_t at = 0;
        for (size_t i = 0; i < kShapes; ++i) {
            const double var = sxx_[i] - sx_[i] * sx_[i] / w_;
            double bi = var > 1e-9 ? std::max(0.0, (sxy_[i] - sx_[i] * sy_ / w_) / var) : 0.0;
            double ai = (sy_ - bi * sx_[i]) / w_;
            if (ai < 0.0) { ai = 0.0; bi = sxy_[i] / sxx_[i]; }
            const double sse = syy_ - 2.0 * (ai * sy_ + bi * sxy_[i]) + ai * ai * w_ + 2.0 * ai * bi * sx_[i] + bi * bi * sxx_[i];
            if (i == 0 || sse < best) { best = sse; at = i; a = ai; b = bi; }
        }
        const auto& g = shape()[at];
        // the error's two parts: between the sizes' means and the curve, and within the sizes (noise); their ratio sets the pool
        double between = 0.0;
        for (size_t t = 1; t <= (size_t) top_; ++t)
            if (n_[t] > 0.0) { const double d = m_[t] / n_[t] - (a + b * g[t]); between += n_[t] * d * d; }
        const double within = std::max(0.0, best - between) / w_, misfit = between / w_ - sizes * within / w_;
        const double pool = misfit > 1e-9 ? std::clamp(within / misfit, kPoolMin, kPoolMax) : kPoolMax;
        for (size_t t = 1; t <= kMaxT; ++t) {
            const double v = (pool * (a + b * g[t]) + m_[t]) / (pool + n_[t]);
            c_[t] = std::max(v, c_[t - 1]);   // more rows never cost less (c_[0] = 0)
        }
    }

    bool on_ = false, ready_ = false, want_more_ = false;
    int top_ = 0, since_ = 0;
    uint64_t seen_ = 0;
    double w_ = 0.0, sy_ = 0.0, syy_ = 0.0, tok_ = 0.0, err_ = 0.1, pe_ = 0.0, pc_ = 0.0, pt_ = 0.0, pq_ = 0.0, pw_ = 0.0;
    std::array<double, kShapes> sx_{}, sxx_{}, sxy_{};
    std::array<double, kMaxT + 1> n_{}, m_{}, c_{};   // by size: weight, weighted ms, the cost used
    int64_t windows_ = 0, chosen_ = 0, longer_ = 0, shorter_ = 0, probes_ = 0, sum_old_ = 0, sum_new_ = 0;
};

}  // namespace strata::spec
