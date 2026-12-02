// ple_early (include/strata/program/ple_early.hpp, STRATA_PLE_EARLY): the switch parse and the range of tokens whose PLE rows are warmed.  No GPU.
#include <cstdio>

#include "strata/program/ple_early.hpp"

using namespace strata::program;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    CHECK(!ple_early_parse(nullptr) && !ple_early_parse("") && !ple_early_parse("0") && !ple_early_parse("11") && ple_early_parse("1"));
    PleEarlyPlan p = ple_early_plan(8820, 10345);                 // a 1,525-token follow-up
    CHECK(p.from == 8820 && p.upto == 10345);
    p = ple_early_plan(0, 100000);                                // a cold long prompt: capped at the cache's half
    CHECK(p.from == 0 && p.upto == kPleEarlyMaxTokens);
    p = ple_early_plan(9000, 9000 + kPleEarlyMinTokens - 1);      // too short: nothing
    CHECK(p.upto == p.from);
    p = ple_early_plan(9000, 9000 + kPleEarlyMinTokens);
    CHECK(p.upto == 9000 + kPleEarlyMinTokens);
    p = ple_early_plan(-5, 1000);                                 // nonsense in: nothing, never a negative range
    CHECK(p.from == 0 && p.upto == 0);
    p = ple_early_plan(500, 400);                                 // resume past the prompt: nothing
    CHECK(p.upto == p.from);
    if (failed) { std::fprintf(stderr, "ple_early_test: %d failure(s)\n", failed); return 1; }
    std::printf("ple_early_test: ok\n");
    return 0;
}
