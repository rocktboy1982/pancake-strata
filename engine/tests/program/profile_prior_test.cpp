// profile_prior.hpp, STRATA_PROFILE_PRIOR: the switch, the rank curve, the prior counts, the blend into the usage counters, and the request-start
// rule shared with the group-E3 seeder (ExpertSeeder::continues).  CPU only.
#include "strata/program/expert_seed.hpp"
#include "strata/program/profile_prior.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace strata::program;

static int checks = 0;
static void check(bool ok, const char* what) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}
static bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

int main() {
    // ---- the switch
    check(parse_profile_prior(nullptr) == 0.0f && parse_profile_prior("") == 0.0f && parse_profile_prior("0") == 0.0f && parse_profile_prior("off") == 0.0f &&
          parse_profile_prior("-4") == 0.0f && parse_profile_prior("4x") == 0.0f && parse_profile_prior("nan") == 0.0f, "off: unset, empty, 0, off, negative, mistyped");
    check(parse_profile_prior("4") == 4.0f && near(parse_profile_prior("0.5"), 0.5, 1e-6) && parse_profile_prior("64") == 64.0f, "a positive number is the strength");
    check(parse_profile_prior("1e12") == kProfilePriorMaxStrength, "cut to the maximum");

    // ---- the rank curve: expected entries per window, decreasing, rate(0) = rate0, the sum over 6,919 pairs ~ the simulator's 30
    check(near(profile_prior_rate(0), kProfilePriorRate0, 1e-6), "rank 0: rate0");
    check(profile_prior_rate(-1) == 0.0f, "negative rank: 0");
    for (int r = 1; r < 5000; ++r) check(profile_prior_rate(r) < profile_prior_rate(r - 1), "strictly decreasing in rank");
    double sum = 0;
    for (int r = 0; r < 6919; ++r) sum += profile_prior_rate(r);
    check(sum > 24.0 && sum < 34.0, "the curve sums to about 29 entries a window over the IQ3_S cache's 6,919 pairs");
    check(near(profile_prior_rate(99) / profile_prior_rate(0), std::pow(100.0, -0.7), 1e-5), "power law, alpha 0.7");

    // ---- the prior counts
    const int64_t NL = 4, NE = 16;
    std::vector<std::pair<int32_t, int32_t>> ranked;
    for (int32_t e = 0; e < 10; ++e)
        for (int32_t l = 0; l < NL; ++l) ranked.emplace_back(l, e);   // 40 ranked of 64; experts 10..15 unranked
    const std::vector<float> p = make_profile_prior(ranked, NL, NE, 4.0f, 0.7f);
    check(p.size() == (size_t) (NL * NE), "size = layers x experts");
    check(near(p[0], 4.0 * kProfilePriorRate0 / 0.3, 1e-4), "rank 0: strength x rate0 / (1 - decay)");
    check(near(p[(size_t) (1 * NE + 0)], 4.0 * profile_prior_rate(1) / 0.3, 1e-4), "rank 1 is (layer 1, expert 0)");
    check(near(p[(size_t) (3 * NE + 9)], 4.0 * profile_prior_rate(39) / 0.3, 1e-4), "the last ranked pair");
    for (int64_t l = 0; l < NL; ++l)
        for (int64_t e = 10; e < NE; ++e) check(p[(size_t) (l * NE + e)] == 0.0f, "unranked pairs: 0");
    float prev = 1e9f;
    for (const auto& pr : ranked) {
        const float v = p[(size_t) pr.first * (size_t) NE + (size_t) pr.second];
        check(v > 0.0f && v < prev, "the prior falls with the rank");
        prev = v;
    }
    const std::vector<float> p8 = make_profile_prior(ranked, NL, NE, 8.0f, 0.7f);
    for (size_t i = 0; i < p.size(); ++i) check(near(p8[i], 2.0 * p[i], 1e-4), "linear in the strength");
    const std::vector<float> p92 = make_profile_prior(ranked, NL, NE, 4.0f, 0.92f);
    check(near(p92[0], 4.0 * kProfilePriorRate0 / 0.08, 1e-3), "decay 0.92: counts scale by 1 / (1 - decay)");
    check(near(make_profile_prior(ranked, NL, NE, 4.0f, 0.0f)[0], p[0], 1e-6) && near(make_profile_prior(ranked, NL, NE, 4.0f, 1.0f)[0], p[0], 1e-6) &&
          near(make_profile_prior(ranked, NL, NE, 4.0f, -2.0f)[0], p[0], 1e-6), "a decay outside (0, 1) is taken as 0.7");
    {
        std::vector<std::pair<int32_t, int32_t>> odd = {{0, 3}, {9, 1}, {1, 99}, {-1, 2}, {0, 3}, {2, 5}};
        const std::vector<float> q = make_profile_prior(odd, NL, NE, 4.0f, 0.7f);
        check(near(q[3], 4.0 * profile_prior_rate(0) / 0.3, 1e-4), "the first valid pair is rank 0");
        check(near(q[(size_t) (2 * NE + 5)], 4.0 * profile_prior_rate(1) / 0.3, 1e-4), "out-of-range pairs and repeats do not take a rank");
        int nz = 0;
        for (float v : q) nz += v != 0.0f;
        check(nz == 2, "only the two valid distinct pairs");
    }
    check(make_profile_prior(ranked, NL, NE, 0.0f, 0.7f)[0] == 0.0f && make_profile_prior(ranked, 0, NE, 4.0f, 0.7f).empty() &&
          make_profile_prior({}, NL, NE, 4.0f, 0.7f)[5] == 0.0f, "strength 0, empty geometry, empty profile: nothing");

    // ---- the blend
    {
        std::vector<float> u(p.size(), 7.0f);
        check(blend_profile_prior(u, p, kProfilePriorKeep), "blend ok");
        check(kProfilePriorKeep == 0.0f, "the simulator's reset=prior replaces the counts");
        for (size_t i = 0; i < u.size(); ++i) check(u[i] == p[i], "keep 0: the counts are the prior");
        std::vector<float> w(p.size(), 8.0f);
        check(blend_profile_prior(w, p, 0.5f), "blend keep .5");
        for (size_t i = 0; i < w.size(); ++i) check(near(w[i], 4.0 + p[i], 1e-5), "usage' = keep x usage + prior");
        std::vector<float> bad(p.size() + 1, 1.0f);
        check(!blend_profile_prior(bad, p, 0.0f) && bad[0] == 1.0f, "size mismatch: nothing changes");
        std::vector<float> none;
        check(!blend_profile_prior(none, none, 0.0f), "empty: nothing");
    }

    // ---- what it does to the tier's choice in the first round (a miniature of adapt()): victims are the lowest counts, candidates need >= 2.0 and a margin
    {
        // one layer, 16 experts, the GPU holds experts 0..7; profile rank = expert id (0 hottest); the request routes 12, 13 (cold by the profile) after the start
        std::vector<float> zero(16, 0.0f);
        std::vector<std::pair<int32_t, int32_t>> rk;
        for (int32_t e = 0; e < 16; ++e) rk.emplace_back(0, e);
        std::vector<float> pr = make_profile_prior(rk, 1, 16, 4.0f, 0.7f);
        std::vector<float> seeded(16, 3.0f);   // stale counts of the previous request on 3 experts of the old working set (all 16 here), to be replaced
        blend_profile_prior(seeded, pr, kProfilePriorKeep);
        // with zero counts every resident ties at 0 (the victim order is arbitrary: the partial sort keeps whichever); with the prior the coldest resident is the one the profile ranks last
        int coldest_zero_ties = 0;
        for (int e = 0; e < 8; ++e) coldest_zero_ties += zero[(size_t) e] == zero[7];
        check(coldest_zero_ties == 8, "without the prior all residents tie at 0");
        int coldest = 0;
        for (int e = 1; e < 8; ++e) if (seeded[(size_t) e] < seeded[(size_t) coldest]) coldest = e;
        check(coldest == 7, "with the prior the first victim is the resident the profile ranks last");
        check(seeded[0] >= 2.0f, "the profile's hottest pair is above the candidate floor (2.0) from the first window");
    }

    // ---- the request-start rule: the next turn of a conversation continues (no seeding), anything else does not
    {
        std::vector<int32_t> conv, next, other;
        for (int i = 0; i < 200; ++i) { conv.push_back(i); next.push_back(i); other.push_back(1000 + i); }
        next.push_back(5000);
        check(!ExpertSeeder::continues(std::vector<int32_t>{}, next), "no outgoing conversation: not a continuation");
        check(ExpertSeeder::continues(conv, next), "the prompt starts with the outgoing tokens: continues");
        check(!ExpertSeeder::continues(conv, other), "a different prompt: new conversation");
        std::vector<int64_t> shortc(10, 1), shortn(10, 1);
        check(!ExpertSeeder::continues(shortc, shortn), "under 64 common tokens: not a continuation (the seeder's rule)");
    }
    std::printf("profile_prior_test: %d checks passed\n", checks);
    return 0;
}
