// MOD_PLAN 11 item 4 (group E3; the conversation work-set half was left out, tested non-positive): the adaptive tier's seed at a request's start (include/strata/program/expert_seed.hpp).  No GPU:
// the tier's usage vector is driven the way generate.cpp drives it (routing adds, round_begin, decay, round_end).
#include <cstdio>
#include <vector>

#include "strata/program/expert_seed.hpp"

using strata::program::ExpertSeeder;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

constexpr int NL = 2, NE = 8, K = 2;

static std::vector<int32_t> toks(int n, int base) {
    std::vector<int32_t> v;
    for (int i = 0; i < n; ++i) v.push_back(base + i);
    return v;
}

// one decode window routing expert `e` of every layer `n` times, then a tier round with decay 0.5
static void window(ExpertSeeder& s, std::vector<float>& u, int e, int n) {
    for (int l = 0; l < NL; ++l) u[(size_t) (l * NE + e)] += (float) n;
    s.round_begin(u);
    for (float& v : u) v *= 0.5f;
}

int main() {
    // off by default: nothing changes
    {
        ExpertSeeder s(NL, NE, K, ExpertSeeder::Config{});
        CHECK(!s.on());
        std::vector<float> u(NL * NE, 1.0f);
        CHECK(s.begin_request(u, toks(100, 0), std::vector<int32_t>{}, "code").empty());
        for (float v : u) CHECK(v == 1.0f);
    }
    // the domain seed is scale * (1 - rank / top), held as a floor for `hold` rounds, then left to decay
    {
        ExpertSeeder::Config c;
        c.domain_scale = 4.0f;
        c.domain_hold = 2;
        ExpertSeeder s(NL, NE, K, c);
        s.add_domain("code", {{0, 3}, {1, 5}, {0, 1}, {1, 7}}, 2);   // top 2: (0,3) -> 4, (1,5) -> 2
        CHECK(s.on() && s.domains() == 1);
        std::vector<float> u(NL * NE, 0.0f);
        CHECK(s.begin_request(u, toks(100, 0), std::vector<int32_t>{}, "prose").empty());   // no such profile
        CHECK(u[3] == 0.0f);
        CHECK(s.begin_request(u, toks(100, 1000), std::vector<int32_t>{}, "code") == "domain profile code");
        CHECK(u[3] == 4.0f && u[NE + 5] == 2.0f && u[1] == 0.0f && u[NE + 7] == 0.0f);
        window(s, u, 0, 0);
        CHECK(u[3] == 2.0f);       // floor laid again before the round (hold 2 -> 1), then decayed
        window(s, u, 0, 0);
        CHECK(u[3] == 2.0f);       // the second held round
        window(s, u, 0, 0);
        CHECK(u[3] == 1.0f);       // released: it decays
        // the same conversation's next turn does not seed again
        std::vector<int32_t> conv = toks(100, 1000);
        std::vector<int32_t> next = toks(150, 1000);
        u.assign(NL * NE, 0.0f);
        CHECK(s.begin_request(u, next, conv, "code").empty());
        CHECK(u[3] == 0.0f);
    }
    if (failed == 0) std::printf("expert_seed_test: ok\n");
    return failed == 0 ? 0 : 1;
}
