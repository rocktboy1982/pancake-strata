// accept_ctl_test: the online cutoff controller of STRATA_SPEC_ADAPT (include/strata/spec/accept_ctl.hpp).  No GPU, no engine.
//   1. off: the cutoff never moves, no event
//   2. a rate curve with its peak at 0.70: the controller climbs from 0.50 and stays on the peak or a neighbour of it
//   3. a flat curve (the plateau of T-118 / T-149): it makes a few short trials and spends most periods on the starting value
//   4. a curve peaked at the start: it never leaves it for good
//   5. begin_request drops a partial period; a window of 0 ms or 0 tokens is no sample
//   6. the start snaps to the grid and the controller never leaves [lo, hi]
#include <cmath>
#include <cstdio>
#include <vector>

#include "strata/spec/accept_ctl.hpp"

using strata::spec::AcceptCtl;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

// tokens per ms of a window at cutoff c: a smooth curve with its peak at `peak`
static double rate_of(double c, double peak, double depth) { return 1.0 - depth * (c - peak) * (c - peak); }

int main() {
    AcceptCtl::Config on;
    on.on = true;
    on.period = 8;
    // 1. off
    {
        AcceptCtl off(AcceptCtl::Config{}, 0.5);
        for (int i = 0; i < 200; ++i) CHECK(off.window(4, 10.0).ev == AcceptCtl::Event::None);
        CHECK(!off.on() && std::fabs(off.cutoff() - 0.5) < 1e-9);
    }
    // 2. a peak at 0.70 (the rate, 4 tokens a window over ms = 40 / (rate * 4): windows of the same 4 tokens, faster when the rate is higher)
    {
        AcceptCtl ctl(on, 0.5);
        std::vector<double> at;
        for (int p = 0; p < 80; ++p) {
            for (int w = 0; w < on.period; ++w) {
                const double c = ctl.cutoff();
                ctl.window(4, 10.0 / rate_of(c, 0.70, 6.0));   // 10 ms at the peak, longer away from it
            }
            at.push_back(ctl.cutoff());
        }
        int near_peak = 0;
        for (size_t i = at.size() / 2; i < at.size(); ++i) near_peak += std::fabs(at[i] - 0.70) < 0.105 ? 1 : 0;
        CHECK(near_peak >= (int) (at.size() / 2) * 0.75);   // in the second half it sits on 0.6 / 0.7 / 0.8 at least 3 periods in 4
        CHECK(std::fabs(ctl.cutoff() - 0.70) < 0.15);
        for (double c : at) CHECK(c >= 0.2 - 1e-9 && c <= 0.8 + 1e-9);
    }
    // 3. flat: a trial never beats the held rate by 1 percent
    {
        AcceptCtl ctl(on, 0.5);
        int at_start = 0, total = 200;
        int trials = 0;
        for (int p = 0; p < total; ++p) {
            for (int w = 0; w < on.period; ++w) {
                const AcceptCtl::Report r = ctl.window(4, 10.0);
                trials += r.ev == AcceptCtl::Event::Trial ? 1 : 0;
                CHECK(r.ev != AcceptCtl::Event::Kept);
            }
            at_start += std::fabs(ctl.cutoff() - 0.5) < 1e-9 ? 1 : 0;
        }
        CHECK(trials >= 3);                       // it does try
        CHECK(at_start >= total * 0.8);           // and the waits between trials double up to 16 periods
    }
    // 4. peaked at the start
    {
        AcceptCtl ctl(on, 0.5);
        int away_last = 0;
        for (int p = 0; p < 120; ++p) {
            for (int w = 0; w < on.period; ++w) ctl.window(4, 10.0 / rate_of(ctl.cutoff(), 0.5, 8.0));
            if (p >= 60) away_last += std::fabs(ctl.cutoff() - 0.5) > 1e-9 ? 1 : 0;
        }
        CHECK(away_last <= 60 * 0.25);
    }
    // 5. begin_request drops the partial period; non-samples are ignored
    {
        AcceptCtl ctl(on, 0.5);
        for (int w = 0; w < on.period - 1; ++w) ctl.window(4, 10.0);
        ctl.begin_request();
        for (int w = 0; w < on.period - 1; ++w) CHECK(ctl.window(4, 10.0).ev == AcceptCtl::Event::None);   // no period closed: the 7 old windows were dropped
        ctl.window(0, 10.0);
        ctl.window(4, 0.0);
        ctl.window(4, -1.0);
        // still one window short of the period: nothing closed yet (the three non-samples were ignored)
        CHECK(ctl.index() == 3);
    }
    // 6. the grid
    {
        AcceptCtl lo(on, 0.0), hi(on, 1.0), mid(on, 0.47);
        CHECK(std::fabs(lo.cutoff() - 0.2) < 1e-9 && std::fabs(hi.cutoff() - 0.8) < 1e-9 && std::fabs(mid.cutoff() - 0.5) < 1e-9);
        AcceptCtl e(on, 0.8);   // the end of the grid: the first trial turns round
        bool saw_trial = false;
        for (int p = 0; p < 6 && !saw_trial; ++p)
            for (int w = 0; w < on.period; ++w) saw_trial = e.window(4, 10.0).ev == AcceptCtl::Event::Trial || saw_trial;
        CHECK(saw_trial && e.cutoff() < 0.8 + 1e-9 && e.cutoff() >= 0.2);
    }
    if (failed) { std::fprintf(stderr, "accept_ctl_test: %d failure(s)\n", failed); return 1; }
    std::printf("accept_ctl_test: ok\n");
    return 0;
}
