// STRATA_DRAFT_AHEAD (LEADS.md Part X X11, QuinnData 80aa020223, MIT): which MTP draft graphs the solo drafter queues before the host
// waits for step j.  Header-only so a CPU test can run it (tests/core/draft_ahead_test.cpp).
//   off (default): step j is queued after the wait for step j-1 (the code as it was).
//   on: step j+1 is queued before the wait for step j, so the GPU does not idle for the host's decision between two steps.
// Graph 0 (the round) is queued before the first wait in both modes; `launched` counts the graphs queued (round + steps).
#pragma once

namespace strata::core {

struct DraftAhead {
    bool on = false;
    int max_steps = 0;   ///< the round is output 0, steps are outputs 1 .. max_steps - 1
    int launched = 1;    ///< graphs queued: the round + steps 1 .. launched - 1

    /// Queue what must be in the stream before the host waits for output j (j = 0: the first wait): step j when it is not queued yet,
    /// and with `on` step j + 1 as well.  `launch(k)` queues step k and returns false on a failed launch (then this returns false).
    template <class Launch>
    bool before_wait(int j, Launch&& launch) {
        if (j >= 1 && launched <= j) {
            if (!launch(j)) return false;
            launched = j + 1;
        }
        if (on && j + 1 < max_steps && launched <= j + 1) {
            if (!launch(j + 1)) return false;
            launched = j + 2;
        }
        return true;
    }
};

}  // namespace strata::core
