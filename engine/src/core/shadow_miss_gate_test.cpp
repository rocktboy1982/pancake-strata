// STRATA_SHADOW_MISS_W (group J): the router-share gate of a shadow-read miss (core/shadow_miss_gate.hpp).  Host only.
#include "strata/core/shadow_miss_gate.hpp"

#include <cmath>
#include <cstdio>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)
using namespace strata::core;

int main() {
    CHECK(shadow_miss_share_parse(nullptr) == 0.0f && shadow_miss_share_parse("") == 0.0f);
    CHECK(shadow_miss_share_parse("0.2") == 0.2f);
    CHECK(shadow_miss_share_parse("0") == 0.0f && shadow_miss_share_parse("1") == 0.0f && shadow_miss_share_parse("1.5") == 0.0f);
    CHECK(shadow_miss_share_parse("-0.1") == 0.0f && shadow_miss_share_parse("abc") == 0.0f);

    // two tokens, k = 4: shares 0.55 0.25 0.15 0.05 and 0.4 0.3 0.2 0.1
    const float w[8] = {0.55f, 0.25f, 0.15f, 0.05f, 0.4f, 0.3f, 0.2f, 0.1f};
    // no gate: every miss reads the shadow, weights or not
    CHECK(shadow_miss_gate_open(w, 0, 4, 0.0f) && shadow_miss_gate_open(nullptr, 0, 4, 0.0f));
    // gate 0.2: only entries whose share is under 0.2 of their token's sum
    CHECK(!shadow_miss_gate_open(w, 0, 4, 0.2f));   // 0.55
    CHECK(!shadow_miss_gate_open(w, 1, 4, 0.2f));   // 0.25
    CHECK(shadow_miss_gate_open(w, 2, 4, 0.2f));    // 0.15
    CHECK(shadow_miss_gate_open(w, 3, 4, 0.2f));    // 0.05
    CHECK(!shadow_miss_gate_open(w, 4, 4, 0.2f));   // token 1: 0.4
    CHECK(!shadow_miss_gate_open(w, 6, 4, 0.2f));   // 0.2 is not under 0.2 (the second token's sum is 1.0)
    CHECK(shadow_miss_gate_open(w, 7, 4, 0.2f));    // 0.1
    // the share is of the token's own sum (weights that do not sum to 1)
    const float u[4] = {2.0f, 1.0f, 0.5f, 0.25f};   // sum 3.75: 0.5 / 3.75 = 0.133 < 0.2, 1.0 / 3.75 = 0.267
    CHECK(shadow_miss_gate_open(u, 2, 4, 0.2f) && shadow_miss_gate_open(u, 3, 4, 0.2f));
    CHECK(!shadow_miss_gate_open(u, 1, 4, 0.2f) && !shadow_miss_gate_open(u, 0, 4, 0.2f));
    // no weights published, a zero sum or a NaN weight: the model's own rows
    CHECK(!shadow_miss_gate_open(nullptr, 3, 4, 0.2f));
    const float z[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    CHECK(!shadow_miss_gate_open(z, 1, 4, 0.2f));
    const float n[4] = {0.5f, NAN, 0.3f, 0.2f};
    CHECK(!shadow_miss_gate_open(n, 1, 4, 0.9f));
    CHECK(!shadow_miss_gate_open(w, -1, 4, 0.2f) && !shadow_miss_gate_open(w, 0, 0, 0.2f));
    if (g_fail == 0) std::printf("shadow_miss_gate_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
