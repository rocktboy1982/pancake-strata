// actq_skip_test: the rule of STRATA_SKIP_UNUSED_ACTQ (include/strata/core/actq_skip.hpp).  No GPU.
#include <cstdint>
#include <cstdio>

#include "strata/core/actq_skip.hpp"

using namespace strata::core;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    CHECK(!actq_skip_parse(nullptr) && !actq_skip_parse("") && !actq_skip_parse("0") && !actq_skip_parse("11") && actq_skip_parse("1"));
    const int32_t all_gpu[10] = {0, 3, 5, 7, 9, 11, 12, 13, 14, 15};
    const int32_t with_skip[10] = {0, -2, 5, -2, 9, 11, 12, 13, 14, 15};
    const int32_t one_cpu[10] = {0, 3, 5, 7, -1, 11, 12, 13, 14, 15};
    const int32_t all_cpu[10] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    CHECK(!actq_token_unused(false, all_gpu, 10) && !actq_token_unused(false, with_skip, 10));   // off: nothing is skipped
    CHECK(actq_token_unused(true, all_gpu, 10));                                                 // every expert on the card
    CHECK(actq_token_unused(true, with_skip, 10));                                               // tail-skipped experts have no job either
    CHECK(!actq_token_unused(true, one_cpu, 10));                                                // one CPU expert needs the row
    CHECK(!actq_token_unused(true, all_cpu, 10));
    CHECK(actq_token_unused(true, all_cpu, 0));                                                  // no experts at all: nothing reads it
    if (failed) { std::fprintf(stderr, "actq_skip_test: %d failure(s)\n", failed); return 1; }
    std::printf("actq_skip_test: ok\n");
    return 0;
}
