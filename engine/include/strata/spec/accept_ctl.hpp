// include/strata/spec/accept_ctl.hpp - STRATA_SPEC_ADAPT=1 (opt-in, default off; LEADS.md Part Z2 S6 rank 3): the draft cutoff chosen online from the measured decode rate.
//
// The window rule (spec/window_rule.hpp) ends a DFlash2 window at the first draft whose probability is below --spec-min-p.  The best cutoff is on a plateau (T-118, T-149, T-160), but
// not the same for every workload: an edit that copies a file accepts nearly everything, prose rejects early.  This controller keeps the cutoff on a grid, measures tokens per ms over a
// period of windows, and hill-climbs: hold the current value for one period (the held measurement), then try the next grid step in the current direction, keep it only if its rate is
// better than the held one by more than `tol`, else go back and flip the direction and wait longer before the next trial (as swap_budget.hpp does for the swap budget).
//
// Lossless: the cutoff only decides how many drafts a window carries; the target verifies every token.  The clock problem of STRATA_ADAPT_SWAPS_AUTO (the idle time and the prompt
// read counted as decode windows, STRATA_SWAP_BUDGET_CLOCK) cannot happen here: a sample is the window's own measured milliseconds (verify + commit + draft, never the prompt), and a
// partial period is dropped at a request boundary (`begin_request`).  Windows whose draft came from a lookup (the cutoff does not govern them) and merged prompt windows are not samples.
// Header-only, no GPU: tests/spec/accept_ctl_test.cpp; tools/pancake/spec_adapt_replay.cpp replays a table of measured (cutoff -> tokens per window, ms per window).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace strata::spec {

class AcceptCtl {
public:
    struct Config {
        bool on = false;
        int period = 16;          ///< windows per measurement (STRATA_SPEC_ADAPT_PERIOD)
        double tol = 0.01;        ///< a trial must beat the held rate by this share (STRATA_SPEC_ADAPT_TOL)
        double lo = 0.20, hi = 0.80, step = 0.10;   ///< the grid of cutoffs
    };

    static Config from_env() {
        Config c;
        const char* v = std::getenv("STRATA_SPEC_ADAPT");
        c.on = v != nullptr && v[0] == '1' && v[1] == '\0';
        if (const char* p = std::getenv("STRATA_SPEC_ADAPT_PERIOD")) c.period = std::max(4, std::atoi(p));
        if (const char* t = std::getenv("STRATA_SPEC_ADAPT_TOL")) c.tol = std::clamp(std::atof(t), 0.0, 0.5);
        return c;
    }

    AcceptCtl() = default;
    /// `start`: the cutoff in force (--spec-min-p), snapped to the nearest grid value.
    AcceptCtl(Config c, double start) : cfg_(c) {
        const int n = (int) std::lround((cfg_.hi - cfg_.lo) / cfg_.step) + 1;
        n_ = std::max(2, n);
        cur_ = best_ = std::clamp((int) std::lround((start - cfg_.lo) / cfg_.step), 0, n_ - 1);
    }

    bool on() const { return cfg_.on; }
    double cutoff() const { return value(cur_); }
    double value(int i) const { return cfg_.lo + cfg_.step * i; }
    int index() const { return cur_; }

    /// A request starts: the partial period is dropped (its windows belong to another conversation's rhythm); the learned state stays.
    void begin_request() {
        tok_ = 0; ms_ = 0; win_ = 0;
    }

    enum class Event { None, Trial, Kept, Back };
    struct Report {
        Event ev = Event::None;
        double from = 0, to = 0, rate = 0, held = 0;   ///< cutoffs, and tokens per ms of the period just closed / of the held value
        int windows = 0;
    };

    /// One decode window: `tokens` it committed (accepted drafts + 1), `ms` its own wall time.  Returns what the period's end decided (Event::None inside a period).
    Report window(int tokens, double ms) {
        Report r;
        if (!cfg_.on || ms <= 0.0 || tokens <= 0) return r;
        tok_ += tokens;
        ms_ += ms;
        if (++win_ < cfg_.period) return r;
        const double rate = tok_ / ms_;
        const int windows = win_;
        tok_ = 0; ms_ = 0; win_ = 0;
        r.rate = rate; r.windows = windows; r.held = best_rate_; r.from = value(cur_);
        if (best_rate_ <= 0.0) {                       // the first period measures the starting cutoff
            best_rate_ = rate;
            r.held = rate;
        } else if (cur_ == best_) {                    // a later period of the held value: smooth its rate
            best_rate_ = 0.5 * (best_rate_ + rate);
            r.held = best_rate_;
        } else if (rate > best_rate_ * (1.0 + cfg_.tol)) {   // the trial is better: adopt it
            best_ = cur_;
            best_rate_ = rate;
            wait_ = 1;
            r.ev = Event::Kept;
            r.to = value(cur_);
            return r;
        } else {                                       // the trial lost: back, flip direction, wait longer
            const double from = value(cur_);
            cur_ = best_;
            dir_ = -dir_;
            wait_ = std::min(wait_ * 2, 16);
            hold_ = wait_;
            r.ev = Event::Back;
            r.from = from;
            r.to = value(cur_);
            return r;
        }
        if (hold_ > 0) { --hold_; return r; }
        int next = cur_ + dir_;
        if (next < 0 || next >= n_) {                  // at the end of the grid: turn round
            dir_ = -dir_;
            next = cur_ + dir_;
        }
        if (next >= 0 && next < n_ && next != cur_) {
            cur_ = next;
            r.ev = Event::Trial;
            r.to = value(cur_);
        }
        return r;
    }

private:
    Config cfg_;
    int n_ = 7, cur_ = 3, best_ = 3, dir_ = 1, wait_ = 1, hold_ = 0, win_ = 0;
    double tok_ = 0, ms_ = 0, best_rate_ = 0;
};

}  // namespace strata::spec
