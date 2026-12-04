// epoch_bandit_serve_test: MOD_PLAN A44, STRATA_BANDIT end to end on the host (group J).  The serve loop of program/generate.cpp
// is mirrored line for line (type -> apply the arm to core/live_knobs.hpp -> begin -> run the window -> end), against a fake engine
// whose window time depends on the knobs the real readers consult:
//   top      defer_top_now() (the rank guard the verifier stages into its mapped word and the plan sink)
//   kmiss    KMissTier::admits() (the adaptive tier's k-th-miss admission)
//   preread  live_knobs().preread_off (ArenaExpertSource::warm posts nothing while set)
// What it proves: the arm changes the readers between windows and only then; a request that is pipelined, or a bandit that is off,
// leaves every switch as configured; the bandit settles on the cheaper arm per window type (copy: top, chat: off, preread always on);
// STRATA_BANDIT_EXACT drops the lossy / rounding switches; STRATA_BANDIT_CORRECT removes a context-position drift that would otherwise
// make the arms tried later look worse.  No GPU, no model.
#include "strata/core/defer_rank.hpp"
#include "strata/core/epoch_bandit.hpp"
#include "strata/core/live_knobs.hpp"
#include "strata/program/kmiss_tier.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)

using namespace strata::core;

static void put_env(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

using Env = std::map<std::string, std::string>;

// the mirror of generate.cpp's A44 block: the config, the typer, the bandit and ebandit_apply
struct ServeBandit {
    BanditConfig cfg;
    BanditTyper typer;
    EpochBandit bandit;
    uint32_t arm_now = 0;
    std::string msg;
    explicit ServeBandit(const Env& env, uint32_t avail) {
        cfg = bandit_config([&](const char* n) -> const char* {
            auto it = env.find(n);
            return it == env.end() ? nullptr : it->second.c_str();
        }, avail, &msg);
        typer = BanditTyper(cfg.type_mode, cfg.type_arg);
        bandit = EpochBandit(cfg, typer.types());
        arm_now = cfg.switches;
    }
    void apply(uint32_t arm) {   // between windows only
        if (arm == arm_now) return;
        LiveKnobs& kn = live_knobs();
        if (cfg.switches & kBanditTop) kn.top.store((arm & kBanditTop) ? defer_top() : 0, std::memory_order_relaxed);
        if (cfg.switches & kBanditKmiss) kn.kmiss_off.store(!(arm & kBanditKmiss), std::memory_order_relaxed);
        if (cfg.switches & kBanditPreread) kn.preread_off.store(!(arm & kBanditPreread), std::memory_order_relaxed);
        arm_now = arm;
    }
};

static void reset_knobs() {
    LiveKnobs& k = live_knobs();
    k.top.store(-1);
    k.kmiss_off.store(false);
    k.preread_off.store(false);
}

// what the readers see right now: the rank guard of a window staged now, the k-th-miss admission, the pre-read posts
struct Readers {
    int top;
    bool kmiss, preread;
};
static Readers readers(const strata::program::KMissTier& kt) {
    return {defer_top_now(), kt.admits(), !live_knobs().preread_off.load()};
}

struct Lcg {
    uint64_t s;
    double next() { s = s * 6364136223846793005ull + 1442695040888963407ull; return (double) (s >> 11) * (1.0 / 9007199254740992.0); }
};

// fake window cost, ms per committed token: chat 10.0 (top +7%), copy 10.0 (top -17%); preread -3% in both; kmiss exact (placement)
// but -1% on copy; drift: + drift_per_4k per 4096 of position
static double window_cost(bool copy, const Readers& r, double pos, double drift_per_4k, Lcg& rng) {
    double c = 10.0;
    if (r.top > 0) c *= copy ? 0.83 : 1.07;
    if (r.preread) c *= 0.97;
    if (r.kmiss && copy) c *= 0.99;
    c += drift_per_4k * pos / 4096.0;
    return c * (1.0 + 0.004 * (rng.next() - 0.5));
}

struct Result {
    int64_t windows_top[2] = {0, 0}, windows_all[2] = {0, 0};   // by type: windows that ran with top on, windows
    int64_t moves_in_window = 0;                                // a knob read inside a window that differs from its start
    double mean_cost[2][8] = {};
    int n_arms = 0;
    std::string summary;
};

// one request of `n` windows: type = copy (lookup share high) or chat; position starts at pos0 and grows by 4 a window
static void run_request(ServeBandit& sb, const strata::program::KMissTier& kt, bool copy, int n, double pos0, double drift,
                        Lcg& rng, Result& res, bool pipelined = false, double pos_step = 4.0) {
    sb.typer.begin_request();
    sb.bandit.begin_request();
    double pos = pos0;
    for (int w = 0; w < n; ++w) {
        const bool first = w == 0;   // a first window keeps the arm the last window had and is not counted
        int ty = -1;
        if (pipelined) sb.apply(sb.cfg.switches);   // every switch as configured
        else if (sb.bandit.on() && !first) {
            ty = sb.typer.type(copy, 4, (int64_t) pos);
            sb.apply(sb.bandit.begin(ty));
        }
        const Readers at_stage = readers(kt);   // what ver.run's staging reads
        const double ms = window_cost(copy, at_stage, pos, drift, rng);
        const Readers at_end = readers(kt);     // nothing moves inside a window
        if (at_end.top != at_stage.top || at_end.kmiss != at_stage.kmiss || at_end.preread != at_stage.preread) ++res.moves_in_window;
        if (ty >= 0) {
            ++res.windows_all[ty];
            if (at_stage.top > 0) ++res.windows_top[ty];
            sb.bandit.end(ty, ms * 3.0, 3, pos);   // 3 committed tokens a window
        }
        sb.typer.note(copy);
        pos += pos_step;
    }
    res.summary = sb.bandit.request_summary(sb.typer);
}

int main() {
    // the readers' own env (read once by the process): the rank guard 3, k-th miss 2 of 4
    put_env("STRATA_VERIFY_DEFER_CPU_TOP", "3");
    put_env("STRATA_ADAPT_KMISS", "2,4");
    const strata::program::KMissTier kt = strata::program::KMissTier::from_env();
    CHECK(kt.on() && kt.admits());
    CHECK(defer_top() == 3);

    // ---- 1. the readers follow the knobs, and the defaults are "as configured"
    reset_knobs();
    CHECK(defer_top_now() == 3 && kt.admits() && !live_knobs().preread_off.load());
    live_knobs().top.store(0);
    CHECK(defer_top_now() == 0);                 // the bandit's "rank guard off for these windows"
    live_knobs().top.store(3);
    CHECK(defer_top_now() == 3);
    live_knobs().top.store(-1);
    live_knobs().kmiss_off.store(true);
    CHECK(kt.on() && !kt.admits());              // paused: on() (the miss history keeps running) but no k-th-miss admission
    reset_knobs();

    // ---- 2. availability: a switch whose own env var is not on (or the engine cannot toggle) is dropped with a message
    {
        ServeBandit sb(Env{{"STRATA_BANDIT", "all"}}, kBanditKmiss);   // only kmiss is available
        CHECK(sb.cfg.switches == kBanditKmiss && sb.bandit.on() && sb.bandit.n_arms() == 2);
        CHECK(sb.msg.find("top dropped") != std::string::npos && sb.msg.find("preread dropped") != std::string::npos);
        ServeBandit none(Env{{"STRATA_BANDIT", "all"}}, 0);
        CHECK(!none.bandit.on());
        ServeBandit off(Env{}, kBanditAll);        // STRATA_BANDIT unset: nothing is toggled
        CHECK(!off.bandit.on() && off.cfg.requested == 0);
    }

    // ---- 3. the mixed session: copy windows want the rank guard, chat windows do not; pre-read always helps
    {
        reset_knobs();
        ServeBandit sb(Env{{"STRATA_BANDIT", "top,kmiss,preread"}, {"STRATA_BANDIT_EPOCH", "8"}, {"STRATA_BANDIT_SKIP", "1"},
                           {"STRATA_BANDIT_MARGIN", "0.01"}}, kBanditAll);
        CHECK(sb.bandit.n_arms() == 8);
        Lcg rng{7};
        Result res;
        for (int rq = 0; rq < 60; ++rq) {
            run_request(sb, kt, true, 80, 0.0, 0.0, rng, res);    // a code edit: the lookup share rises over the request
            run_request(sb, kt, false, 80, 0.0, 0.0, rng, res);   // chat
        }
        CHECK(res.moves_in_window == 0);                         // the knobs never moved inside a window
        CHECK(res.windows_all[0] > 0 && res.windows_all[1] > 0);
        // the arm each type's epoch settled on: type 1 = copy (top on most of the time), type 0 = chat (top off)
        const double share_top_copy = (double) res.windows_top[1] / (double) res.windows_all[1];
        const double share_top_chat = (double) res.windows_top[0] / (double) res.windows_all[0];
        std::printf("serve bandit session: top on in %.0f%% of copy windows, %.0f%% of chat windows; request windows %s\n",
                    100.0 * share_top_copy, 100.0 * share_top_chat, res.summary.c_str());
        CHECK(share_top_copy > 0.6);                              // earns its keep on copies
        CHECK(share_top_chat < 0.4);                              // costs 7% on chat: mostly off
        CHECK(share_top_copy > share_top_chat + 0.3);
        CHECK(!res.summary.empty() && res.summary.find(':') != std::string::npos);   // the DONE line's bandit= field
        // the knobs after a pipelined request are as configured again
        run_request(sb, kt, true, 10, 0.0, 0.0, rng, res, /*pipelined=*/true);
        CHECK(defer_top_now() == 3 && kt.admits() && !live_knobs().preread_off.load());
    }

    // ---- 4. STRATA_BANDIT_EXACT: =1 drops the lossy switch (top), =2 the rounding one (kmiss) too: the text stays the switches-off text
    {
        reset_knobs();
        ServeBandit e1(Env{{"STRATA_BANDIT", "all"}, {"STRATA_BANDIT_EXACT", "1"}}, kBanditAll);
        CHECK(e1.cfg.switches == (kBanditKmiss | kBanditPreread));
        ServeBandit e2(Env{{"STRATA_BANDIT", "all"}, {"STRATA_BANDIT_EXACT", "2"}}, kBanditAll);
        CHECK(e2.cfg.switches == kBanditPreread);
        Lcg rng{3};
        Result res;
        for (int rq = 0; rq < 20; ++rq) run_request(e2, kt, true, 60, 0.0, 0.0, rng, res);
        CHECK(live_knobs().top.load() == -1);                    // the rank guard knob was never written
        CHECK(!live_knobs().kmiss_off.load());                   // nor k-th miss
        reset_knobs();
    }

    // ---- 5. STRATA_BANDIT_CORRECT: the context position drifts up through the session (every window 4 positions later, the
    // fake cost rises with it).  Arms are tried once each in order, so uncorrected the arms tried later look worse by the drift
    // alone; the Athena correction subtracts the workload-driven part and the arms' costs come out near equal.
    {
        // preread only: the two arms ("off", "preread") cost 10 vs 9.7; with drift they are 10 + d vs 9.7 + d' where d' > d
        auto mean_gap = [&](bool correct) {
            reset_knobs();
            Env env{{"STRATA_BANDIT", "preread"}, {"STRATA_BANDIT_EPOCH", "16"}, {"STRATA_BANDIT_SKIP", "1"},
                    {"STRATA_BANDIT_TYPE", "one"}, {"STRATA_BANDIT_RULE", "eps:0"}, {"STRATA_BANDIT_DECAY", "1"}};
            if (correct) env["STRATA_BANDIT_CORRECT"] = "1";
            ServeBandit sb(env, kBanditAll);
            CHECK(sb.cfg.correct == correct);
            Lcg rng{11};
            Result res;
            // two epochs of 17 counted windows (the arms are tried once each in order, "off" first); the position grows by 256 a
            // window, so the second epoch runs 4352 positions later: +4.25 ms/token of drift at 4 ms/token per 4096
            run_request(sb, kt, false, 1 + 2 * 17, 0.0, 4.0, rng, res, false, 256.0);
            CHECK(sb.bandit.epochs(0) == 2);
            const double m_off = sb.bandit.mean(0, 0), m_pre = sb.bandit.mean(0, 1);
            CHECK(m_off > 0.0 && m_pre > 0.0);
            return m_pre - m_off;   // the true gap is -0.3 ms/token (preread helps)
        };
        const double gap_plain = mean_gap(false), gap_corr = mean_gap(true);
        std::printf("serve bandit drift: preread - off = %.3f ms/token uncorrected, %.3f corrected (truth -0.300)\n", gap_plain, gap_corr);
        CHECK(gap_plain > 2.0);                          // the drift reverses the gain (the later arm ran later in the drift)
        CHECK(std::fabs(gap_corr + 0.3) < 0.5);          // the correction recovers it (within 0.5 of the truth)
    }

    reset_knobs();
    if (g_fail == 0) std::printf("epoch_bandit_serve_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
