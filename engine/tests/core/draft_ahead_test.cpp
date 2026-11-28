// draft_ahead.hpp (STRATA_DRAFT_AHEAD, LEADS.md Part X X11): the launch schedule of the solo MTP draft chain. CPU only.
// Off: step j is queued after the wait for step j-1 (the order before the switch).  On: step j+1 is queued before the wait for step j.
#include "strata/core/draft_ahead.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

using strata::core::DraftAhead;

static int checks = 0;
static void check(bool ok, const char* what) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

// The chain loop of MtpDrafter::draft, events in order: step k queued = 100 + k, the host waited for output k = k.  A chain of `n`
// outputs out of `max_steps`: the loop stops after output n - 1.
static std::vector<int> run(bool on, int max_steps, int n) {
    std::vector<int> ev;
    DraftAhead s;
    s.on = on;
    s.max_steps = max_steps;
    auto launch = [&](int k) { ev.push_back(100 + k); return true; };
    s.before_wait(0, launch);
    ev.push_back(0);
    for (int j = 1; j < max_steps && j < n; ++j) {
        s.before_wait(j, launch);
        ev.push_back(j);
    }
    return ev;
}

int main() {
    {
        const std::vector<int> want = {0, 101, 1, 102, 2, 103, 3};
        check(run(false, 4, 4) == want, "off: step j queued after the wait for j-1");
    }
    {
        const std::vector<int> want = {101, 0, 102, 1, 103, 2, 3};
        check(run(true, 4, 4) == want, "on: step j+1 queued before the wait for step j");
    }
    {
        // on, a chain of 2 outputs out of 4: step 1 is used, step 2 is the one speculative step
        const std::vector<int> want = {101, 0, 102, 1};
        check(run(true, 4, 2) == want, "on, chain of 2: one speculative step");
    }
    for (int max_steps = 1; max_steps <= 16; ++max_steps)
        for (int n = 1; n <= max_steps; ++n)
            for (int on = 0; on < 2; ++on) {
                const std::vector<int> e = run(on != 0, max_steps, n);
                std::vector<int> seen(40, 0), q(40, 0);
                int queued = 0;
                for (int v : e) {
                    if (v >= 100) { ++seen[v - 100]; q[v - 100] = 1; ++queued; }
                    else if (v >= 1) check(q[v] == 1, "the wait for step j comes after step j was queued");
                }
                for (int k = 0; k < 40; ++k) check(seen[k] <= 1, "a step is queued at most once");
                for (int k = max_steps; k < 40; ++k) check(seen[k] == 0, "no step past max_steps - 1");
                if (!on) check(queued == n - 1, "off: only the steps the chain uses");
                else check(queued >= n - 1 && queued <= n && queued <= max_steps - 1, "on: at most one speculative step");
            }
    {
        DraftAhead s;
        s.on = true;
        s.max_steps = 4;
        check(!s.before_wait(0, [](int) { return false; }), "a failed launch is reported");
    }
    std::printf("draft_ahead_test: %d checks passed\n", checks);
    return 0;
}
