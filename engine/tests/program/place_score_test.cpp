// STRATA_ADAPT_PLACE (code lead C, IQ3_S): the cost-weighted admission rule in include/strata/program/place_score.hpp.  Pure logic, no GPU, no engine.
//   1. admission math with clean and unclean victims; the benefit against the swap cost
//   2. hysteresis (the candidate must beat the victim by STRATA_PLACE_HYST)
//   3. horizon scaling (a longer horizon admits what a shorter one drops)
//   4. the clean-victim tie-break (within 10% of the best benefit) and its limit
//   5. determinism (same input, same order; equal items keep the input order)
//   6. switch parsing, env overrides, the unset switch is a no-op (mode 0; cfg_from_env reads nothing else)
//   7. apply(): the generate.cpp hook on a mock swap list (usage lookup, blob-size scaling, clean predicate, totals, the request line)
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "strata/program/place_score.hpp"

namespace pl = strata::program::place;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

static void set_env(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v == nullptr ? "" : v);
#else
    if (v == nullptr) unsetenv(k); else setenv(k, v, 1);
#endif
}

static pl::Item mk(double rc, double rv, bool clean) {
    pl::Item it;
    it.rate_c = rc; it.rate_v = rv;
    it.cpu_us_c = it.cpu_us_v = 100.0;
    it.h2d_us = 85.0; it.d2h_us = 85.0; it.commit_us = 170.0;
    it.clean = clean;
    return it;
}

struct Sw { float gain; int32_t layer, in, out; };

int main() {
    pl::Cfg c;
    c.mode = 1;   // defaults: horizon 64, hyst 1.3, H2D 85, D2H 85, commit 170, cpu 100
    // 1. cost: clean 85 us, unclean 340 us
    CHECK(pl::swap_cost_us(mk(0, 0, true)) == 85.0);
    CHECK(pl::swap_cost_us(mk(0, 0, false)) == 340.0);
    {   // rate 0.05 vs 0: benefit = 5 us * 64 = 320 us: pays a clean swap (85), not an unclean one (340)
        const pl::Verdict a = pl::judge(c, mk(0.05, 0, true)), b = pl::judge(c, mk(0.05, 0, false));
        CHECK(std::fabs(a.benefit_us - 320.0) < 1e-9 && std::fabs(b.benefit_us - 320.0) < 1e-9);
        CHECK(a.admit && !b.admit);
        CHECK(a.cost_us == 85.0 && b.cost_us == 340.0);
    }
    {   // benefit exactly equal to the cost is not enough (strict)
        pl::Cfg e = c; e.horizon = 17.0;   // 5 us x 17 = 85
        CHECK(!pl::judge(e, mk(0.05, 0, true)).admit);
        e.horizon = 17.5;
        CHECK(pl::judge(e, mk(0.05, 0, true)).admit);
    }
    // 2. hysteresis: 1.3 x: rate_v 1.0 needs rate_c > 1.3
    CHECK(!pl::judge(c, mk(1.3, 1.0, true)).admit);   // equal to the product: not strictly above
    CHECK(!pl::judge(c, mk(1.25, 1.0, true)).admit);  // benefit 1600 us >> cost, hysteresis alone drops it
    CHECK(pl::judge(c, mk(1.31, 1.0, true)).admit);
    {
        pl::Cfg e = c; e.hyst = 1.0;
        CHECK(pl::judge(e, mk(1.25, 1.0, true)).admit);
        CHECK(!pl::judge(e, mk(1.0, 1.0, true)).admit);   // equal scores: no gain
        CHECK(!pl::judge(e, mk(0.0, 0.0, true)).admit);
    }
    // a candidate that is worse than the victim is never admitted
    CHECK(!pl::judge(c, mk(0.5, 1.0, true)).admit);
    // 3. horizon scaling: rate 0.02 vs 0 = 2 us per window: 8 windows 16 us (no), 64 windows 128 us (clean yes, unclean no), 256 windows 512 us (both)
    {
        pl::Cfg e = c;
        e.horizon = 8;   CHECK(!pl::judge(e, mk(0.02, 0, true)).admit);
        e.horizon = 64;  CHECK(pl::judge(e, mk(0.02, 0, true)).admit && !pl::judge(e, mk(0.02, 0, false)).admit);
        e.horizon = 256; CHECK(pl::judge(e, mk(0.02, 0, true)).admit && pl::judge(e, mk(0.02, 0, false)).admit);
        CHECK(std::fabs(pl::judge(e, mk(0.02, 0, true)).benefit_us - 512.0) < 1e-9);
    }
    // per-layer CPU cost: the same rates, a dearer layer pays
    {
        pl::Item it = mk(0.02, 0, false);
        it.cpu_us_c = it.cpu_us_v = 400.0;   // 8 us per window x 64 = 512 > 340
        CHECK(pl::judge(c, it).admit);
    }
    // 4. clean tie-break: benefits 1000 (unclean), 950 (clean) within 10%: the clean one goes first; 800 (clean) is outside the band
    {
        // benefit = (rc - 0) * 100 * 64 => rc = benefit / 6400
        std::vector<pl::Item> v = { mk(1000.0 / 6400, 0, false), mk(950.0 / 6400, 0, true), mk(800.0 / 6400, 0, true) };
        pl::Stats st;
        const auto o = pl::rank(c, v, &st);
        CHECK(o.size() == 3 && o[0] == 1 && o[1] == 0 && o[2] == 2);
        CHECK(st.candidates == 3 && st.admitted == 3 && st.dropped == 0 && st.clean_victims == 2);
        // tie off: a 0% band keeps the pure benefit order
        pl::Cfg e = c; e.tie = 0.0;
        const auto o2 = pl::rank(e, v);
        CHECK(o2.size() == 3 && o2[0] == 0 && o2[1] == 1 && o2[2] == 2);
        // only the band is searched: 1000 unclean, 880 clean (12% below): order stays
        std::vector<pl::Item> w = { mk(1000.0 / 6400, 0, false), mk(880.0 / 6400, 0, true) };
        const auto o3 = pl::rank(c, w);
        CHECK(o3.size() == 2 && o3[0] == 0 && o3[1] == 1);
    }
    // ranking drops the net-negative ones and counts them
    {
        std::vector<pl::Item> v = { mk(0.001, 0, false), mk(2.0, 0, false), mk(0.05, 0, true), mk(1.0, 0.9, true), mk(0.0, 0.0, true) };
        pl::Stats st;
        const auto o = pl::rank(c, v, &st);
        CHECK(o.size() == 2 && o[0] == 1 && o[1] == 2);
        CHECK(st.candidates == 5 && st.admitted == 2 && st.dropped == 3 && st.clean_victims == 1);
        CHECK(pl::line(st) == "placement: candidates 5, admitted 2, dropped 3 (net negative), clean victims 1");
    }
    // 5. determinism: equal items keep the input order, twice the same
    {
        std::vector<pl::Item> v;
        for (int i = 0; i < 20; ++i) v.push_back(mk(0.5, 0.0, i % 3 == 0));
        const auto a = pl::rank(c, v), b = pl::rank(c, v);
        CHECK(a == b && a.size() == 20);
        // clean ones (0, 3, 6, ...) are within the band of the head: the first is clean (index 0) then the unclean head (1) is followed by the clean 3
        CHECK(a[0] == 0);
        std::vector<size_t> seen(20, 0);
        for (size_t i : a) ++seen[i];
        for (int i = 0; i < 20; ++i) CHECK(seen[(size_t) i] == 1);
    }
    CHECK(pl::rank(c, {}).empty());
    // 6. parsing and the no-op of an unset switch
    CHECK(pl::parse_mode(nullptr) == 0 && pl::parse_mode("") == 0 && pl::parse_mode("0") == 0 && pl::parse_mode("3") == 0 && pl::parse_mode("12") == 0 && pl::parse_mode("on") == 0);
    CHECK(pl::parse_mode("1") == 1 && pl::parse_mode("2") == 2);
    CHECK(pl::parse_pos("x", 5, 0, 10) == 5 && pl::parse_pos("-1", 5, 0, 10) == 5 && pl::parse_pos("11", 5, 0, 10) == 5 && pl::parse_pos("3.5", 5, 0, 10) == 3.5 && pl::parse_pos(nullptr, 5, 0, 10) == 5);
    set_env("STRATA_ADAPT_PLACE", nullptr);
    set_env("STRATA_PLACE_HYST", "9");   // set, but the switch is off: not read
    {
        const pl::Cfg u = pl::cfg_from_env();
        CHECK(u.mode == 0 && u.hyst == 1.3 && u.horizon == 64.0);
    }
    set_env("STRATA_ADAPT_PLACE", "1");
    set_env("STRATA_PLACE_HYST", "1.5"); set_env("STRATA_PLACE_HORIZON", "128"); set_env("STRATA_PLACE_H2D_US", "50");
    set_env("STRATA_PLACE_D2H_US", "60"); set_env("STRATA_PLACE_COMMIT_US", "70"); set_env("STRATA_PLACE_CPU_US", "200");
    {
        const pl::Cfg u = pl::cfg_from_env();
        CHECK(u.mode == 1 && u.hyst == 1.5 && u.horizon == 128.0 && u.h2d_us == 50.0 && u.d2h_us == 60.0 && u.commit_us == 70.0 && u.cpu_us == 200.0);
    }
    set_env("STRATA_PLACE_HYST", "0.5"); set_env("STRATA_PLACE_HORIZON", "abc");   // bad values: the defaults
    {
        const pl::Cfg u = pl::cfg_from_env();
        CHECK(u.hyst == 1.3 && u.horizon == 64.0);
    }
    for (const char* k : {"STRATA_ADAPT_PLACE", "STRATA_PLACE_HYST", "STRATA_PLACE_HORIZON", "STRATA_PLACE_H2D_US", "STRATA_PLACE_D2H_US", "STRATA_PLACE_COMMIT_US", "STRATA_PLACE_CPU_US"})
        set_env(k, nullptr);
    // 7. apply(): mock swap list; 2 layers x 8 experts, usage counts, decay 0.7 / every 4 -> rate_scale 0.075
    {
        std::vector<float> u(16, 0.0f);
        const double rs = (1.0 - 0.7) / 4.0;
        // layer 0: swap 0<-1 (count 20 vs 0), layer 0: swap 2<-3 (count 20 vs 19: hysteresis drop), layer 1: swap 4<-5 (count 3 vs 0)
        u[1] = 20; u[0] = 0;  u[3] = 20; u[2] = 19;  u[8 + 5] = 3; u[8 + 4] = 0;
        std::vector<Sw> swaps = { {20, 0, 1, 0}, {1, 0, 3, 2}, {3, 1, 5, 4} };
        const std::vector<Sw> before = swaps;
        pl::Stats tot;
        // layer 1's slots are twice the size (4.1 MB): its CPU cost and its copy costs double; every victim of layer 0 is unclean, of layer 1 clean
        pl::apply(c, swaps, u.data(), 8, rs, [](int64_t l, int64_t) { return l == 1; },
                  [](int64_t l) { return l == 1 ? 4.1e6 : 2.05e6; }, tot);
        // swap 0: rate 20*0.075=1.5 -> 150 us x64 = 9600 > 340 yes; swap 1: 1.5 vs 1.425: hysteresis drop; swap 2: rate 0.225, cpu 200 -> 45 us x64 = 2880 > 170 yes
        CHECK(swaps.size() == 2 && swaps[0].layer == 0 && swaps[0].in == 1 && swaps[1].layer == 1 && swaps[1].in == 5);
        CHECK(tot.candidates == 3 && tot.admitted == 2 && tot.dropped == 1 && tot.clean_victims == 1);
        // a second call adds to the totals
        std::vector<Sw> again = before;
        pl::apply(c, again, u.data(), 8, rs, [](int64_t l, int64_t) { return l == 1; }, [](int64_t l) { return l == 1 ? 4.1e6 : 2.05e6; }, tot);
        CHECK(tot.candidates == 6 && tot.admitted == 4 && tot.dropped == 2 && tot.clean_victims == 2);
        // an empty list stays empty
        std::vector<Sw> none;
        pl::apply(c, none, u.data(), 8, rs, [](int64_t, int64_t) { return true; }, [](int64_t) { return 2.05e6; }, tot);
        CHECK(none.empty() && tot.candidates == 6);
    }
    {   // 8. STRATA_RESIDENT_SPARE: an unclean victim with a spare RAM slot free costs H2D + D2H (no commit memcpy)
        pl::Item sp = mk(0.05, 0, false);
        sp.spare = true;
        CHECK(pl::swap_cost_us(sp) == 170.0);
        CHECK(pl::swap_cost_us(mk(0, 0, false)) == 340.0 && pl::swap_cost_us(mk(0, 0, true)) == 85.0);
        // benefit 320 us: pays 170 (spare), not 340 (copy back through the exchange buffer)
        CHECK(pl::judge(c, sp).admit && !pl::judge(c, mk(0.05, 0, false)).admit);
        sp.clean = true;   // a clean victim stays the cheapest whatever the spare flag says
        CHECK(pl::swap_cost_us(sp) == 85.0);
        // apply(): the spare predicate reaches the cost (layer 1 has a spare slot, layer 0 none); the 8-argument form is unchanged
        std::vector<float> u(2 * 8, 0.0f);
        u[0 * 8 + 1] = 100.0f;   // layer 0: candidate 1, victim 2
        u[1 * 8 + 1] = 100.0f;   // layer 1: the same
        const double rs = 0.0005;   // 100 counts -> 0.05 hits per window: benefit 320 us
        std::vector<Sw> a = {{1, 0, 1, 2}, {1, 1, 1, 2}}, b = a;
        pl::Stats t1, t2;
        pl::apply(c, a, u.data(), 8, rs, [](int64_t, int64_t) { return false; }, [](int64_t) { return 2.05e6; }, t1,
                  [](int64_t l) { return l == 1; });
        pl::apply(c, b, u.data(), 8, rs, [](int64_t, int64_t) { return false; }, [](int64_t) { return 2.05e6; }, t2);
        CHECK(a.size() == 1 && a[0].layer == 1 && t1.admitted == 1 && t1.dropped == 1);
        CHECK(b.empty() && t2.dropped == 2);
    }
    if (failed == 0) std::printf("place_score_test: all passed\n");
    return failed == 0 ? 0 : 1;
}
