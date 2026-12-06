// include/strata/core/nan_streak.hpp - STRATA_NAN_RESTART=n (default off): the rule that ends the engine after n requests in a row
// that met non-finite logits (#879), so the server starts a clean process instead of failing every later request.
//
// Why (TEST_LEDGER.md T-2153, q4base on Qwen4-35B-A3B, 7900 XT): in 3 of the 4 engine starts that met non-finite logits the events did not stop
// after the first one (start 9: 74 of 79 requests, start 3: 27 of 29, start 1: 10 of 14), although each event already drops the live session, the
// checkpoints and the parked conversations.  The state that stays poisoned is therefore not in a conversation, and a new process is the one
// reset the engine has.  A process end is what a fatal GPU error already does (generate.cpp exit_gpu_fatal: "ERR fatal GPU error: ..." on stdout,
// exit 3, the server fails the request in flight and starts the engine on the next request).
//
// Exactness: no request that finishes finite changes by a bit; only the process after a streak of failed requests is replaced.
// Pure host logic (no GPU, no environment read inside): host test src/core/nan_streak_test.cpp.
#pragma once

#include <cstdlib>

namespace strata::core {

class NanStreak {
public:
    /// `limit` <= 0: off (every call is a no-op and escalate() is never true)
    explicit NanStreak(int limit = 0) : limit_(limit > 0 ? limit : 0) {}

    /// STRATA_NAN_RESTART text -> limit: a positive integer up to 1000, anything else (unset, 0, words, negative) is off.
    static int limit_from_text(const char* v) {
        if (v == nullptr || v[0] == '\0') return 0;
        char* end = nullptr;
        const long x = std::strtol(v, &end, 10);
        if (end == v || *end != '\0' || x < 1 || x > 1000) return 0;
        return (int) x;
    }

    bool on() const { return limit_ > 0; }
    int limit() const { return limit_; }
    int streak() const { return streak_; }
    long total() const { return total_; }

    /// A request met non-finite logits.  Call once per request (a second call for the same request would count it twice: the caller guards).
    void hit() {
        if (!on()) return;
        ++streak_;
        ++total_;
    }
    /// A request began and the one before it was clean (or there was none): the streak ends.
    void clean() { streak_ = 0; }

    /// True once `limit` requests in a row ended in non-finite logits.
    bool escalate() const { return on() && streak_ >= limit_; }

private:
    int limit_ = 0;
    int streak_ = 0;
    long total_ = 0;
};

}  // namespace strata::core
