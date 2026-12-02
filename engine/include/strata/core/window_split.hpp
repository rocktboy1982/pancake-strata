#pragma once
// pancake STRATA_WINDOW_SPLIT=1 (opt-in, diagnostic, default off): one record per serial decode round of the host timeline, printed at the
// request's end.  STRATA_DECODE_TIMING already prints the per-request AVERAGE of the verify window's parts; this adds what an average cannot
// give: one row per window (so a median and a p90, and the long windows that carry the idle between GPU windows) and the gap parts the
// average folds into "other".
//
// Host stamps only: std::chrono::steady_clock reads and subtractions of the verifier's own host accumulators (ms_wait / ms_pool / ms_host,
// the pool's ms_plan / ms_actq / ms_jobs / ms_run) that the window already keeps.  It adds no GPU call: no event, no stream or device
// synchronisation, no extra launch, no change to what the window does, so it does not move the GPU timeline it measures.  Unset or 0:
// nothing is read, nothing is allocated, nothing is printed.
//
// One record, all in ms, ordered as the round runs.  period is the whole round, from the end of the previous round's record to the end of
// this one, so the parts below sum to it (the check is in the unit test and in tools/pancake/window_split.py):
//   head     previous round's end .. top of this round (acceptance tail of the loop: token hand-over, x / p update, the loop test)
//   presync  top of round .. before the adapt wait (window build: drafts into the window, keep_sync, per-window resets)
//   adapt    the adaptive tier's wait before the window (asw_wait: tier tick, swap tick)
//   pre      end of the adapt wait .. window start (ECAP cap, penalty tails, K/V growth, bandit, set_spec_*)
//   run      window start .. verdict (ver.run through the acceptance: launch, per-layer host loop, final wait, accept / sample)
//     wait   run: GPU-reach wait (host waited for the GPU to reach a layer's doorbell; Verifier::ms_wait)
//     pool   run: per-layer host work (Verifier::ms_pool: plan + actq + jobs + CPU experts below)
//     stage  run: staging before the launch, PLE gather (Verifier::ms_host)
//     rest   run minus wait, pool, stage: launch call, final GPU wait after the last layer, verdict / acceptance on the host
//   commit   verdict .. commit / emit done (set_commit_async, token emit, stdout flush)
//   draft    next draft (MTP / DFlash2 draft call)
//   join     the adaptive tier's join after the draft (adapt_join)
//   tail     draft end .. record (pcie_auto_step, tier-choice window, policy / bandit bookkeeping)
// plan / actq / jobs / cpu are parts of pool (the pool's per-layer plan, activation quantisation, job posting, CPU expert compute).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::core {

struct WindowSplitRec {
    int T = 0;           // rows in the window
    int tokens = 0;      // tokens the round committed
    int prompt = 0;      // 1: a first or merged window (it carries prompt rows): leave it out of a decode statistic
    double head = 0, presync = 0, adapt = 0, pre = 0;
    double run = 0, wait = 0, pool = 0, stage = 0;
    double plan = 0, actq = 0, jobs = 0, cpu = 0;
    double commit = 0, draft = 0, join = 0, tail = 0;
    double period() const { return head + presync + adapt + pre + run + commit + draft + join + tail; }
    double rest() const { return run - wait - pool - stage; }
};

// STRATA_WINDOW_SPLIT: unset, empty or 0 = off; 1 = on with the default cap; N > 1 = on, at most N records kept per request.
inline int window_split_cap(const char* env) {
    if (env == nullptr || env[0] == '\0') return 0;
    const long v = std::strtol(env, nullptr, 10);
    if (v <= 0) return 0;
    return v == 1 ? 8192 : (int) (v > 1000000 ? 1000000 : v);
}

class WindowSplitLog {
public:
    explicit WindowSplitLog(int cap = 0) : cap_(cap) { if (cap_ > 0) recs_.reserve((size_t) (cap_ < 1024 ? cap_ : 1024)); }
    bool on() const { return cap_ > 0; }
    void reset() { recs_.clear(); dropped_ = 0; }
    void add(const WindowSplitRec& r) {
        if (cap_ <= 0) return;
        if ((int) recs_.size() < cap_) recs_.push_back(r);
        else ++dropped_;
    }
    size_t size() const { return recs_.size(); }
    int64_t dropped() const { return dropped_; }
    const std::vector<WindowSplitRec>& recs() const { return recs_; }

    // One line, key=value, ms with 3 decimals; tools/pancake/window_split.py parses exactly this.
    static std::string format(size_t idx, const WindowSplitRec& r) {
        char b[640];
        std::snprintf(b, sizeof b,
                      "strata window split: w=%zu T=%d tok=%d pw=%d period=%.3f head=%.3f presync=%.3f adapt=%.3f pre=%.3f run=%.3f "
                      "wait=%.3f pool=%.3f stage=%.3f rest=%.3f plan=%.3f actq=%.3f jobs=%.3f cpu=%.3f commit=%.3f draft=%.3f "
                      "join=%.3f tail=%.3f",
                      idx, r.T, r.tokens, r.prompt, r.period(), r.head, r.presync, r.adapt, r.pre, r.run, r.wait, r.pool, r.stage,
                      r.rest(), r.plan, r.actq, r.jobs, r.cpu, r.commit, r.draft, r.join, r.tail);
        return b;
    }
    std::string header(const char* why = "") const {
        char b[200];
        std::snprintf(b, sizeof b, "strata window split: %zu windows kept (%lld dropped past the cap of %d)%s%s", recs_.size(),
                      (long long) dropped_, cap_, why[0] ? ", " : "", why);
        return b;
    }

private:
    int cap_ = 0;
    int64_t dropped_ = 0;
    std::vector<WindowSplitRec> recs_;
};

}  // namespace strata::core
