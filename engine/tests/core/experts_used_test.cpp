// CPU-only: STRATA_Q36_EXPERTS_USED (recovered from the old line, include/strata/core/experts_used.hpp): unset or empty keeps the file's
// count, 1 .. file_value is taken, anything else is refused with a message (a typo is never taken for the file's value).
#include "strata/core/experts_used.hpp"

#include <cstdio>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
    using strata::core::resolve_experts_used;
    int64_t k = 0;
    std::string err;
    CHECK(resolve_experts_used(nullptr, 8, k, err) && k == 8);
    CHECK(resolve_experts_used("", 8, k, err) && k == 8);
    CHECK(resolve_experts_used("6", 8, k, err) && k == 6);
    CHECK(resolve_experts_used("1", 8, k, err) && k == 1);
    CHECK(resolve_experts_used("8", 8, k, err) && k == 8);
    err.clear();
    CHECK(!resolve_experts_used("9", 8, k, err) && !err.empty() && k == 8);
    CHECK(!resolve_experts_used("0", 8, k, err));
    CHECK(!resolve_experts_used("-3", 8, k, err));
    CHECK(!resolve_experts_used("six", 8, k, err));
    CHECK(!resolve_experts_used("6x", 8, k, err));
    CHECK(!resolve_experts_used("99999999999999999999", 8, k, err));
    if (fails) return 1;
    std::printf("experts_used_test: all checks passed\n");
    return 0;
}
