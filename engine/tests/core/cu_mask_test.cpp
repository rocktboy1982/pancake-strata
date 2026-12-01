// tests/core/cu_mask_test.cpp - STRATA_AUX_CU_MASK parsing (header-only, no GPU).
#include "strata/core/cu_mask.hpp"

#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
    using namespace strata::core;
    // off: nothing parses to a mask
    CHECK(parse_cu_mask(nullptr).empty());
    CHECK(parse_cu_mask("").empty());
    CHECK(parse_cu_mask("0").empty());
    CHECK(parse_cu_mask("0x0000").empty());
    CHECK(parse_cu_mask("zz").empty());
    CHECK(parse_cu_mask("0xfg").empty());
    CHECK(parse_cu_mask("1ffffffffffffffffffffffff").empty());      // 25 digits: over 96 bits
    // words, least significant first
    CHECK((parse_cu_mask("f") == std::vector<uint32_t>{0xFu}));
    CHECK((parse_cu_mask("0xF") == std::vector<uint32_t>{0xFu}));
    CHECK((parse_cu_mask("  ff  ") == std::vector<uint32_t>{0xFFu}));
    CHECK((parse_cu_mask("1_0000_0000") == std::vector<uint32_t>{0u, 1u}));           // CU 32
    CHECK((parse_cu_mask("deadbeef") == std::vector<uint32_t>{0xDEADBEEFu}));
    // CUs 80-83 (the top four of an 84-CU RX 7900 XT): f followed by 20 zeros = bit 80..83 = word 2, bits 16..19
    const auto top4 = parse_cu_mask("f00000000000000000000");
    CHECK(top4.size() == 3 && top4[0] == 0u && top4[1] == 0u && top4[2] == 0xF0000u);
    CHECK(cu_mask_count(top4) == 4);
    CHECK(cu_mask_count(parse_cu_mask("ffffffffffffffffffffffff")) == 96);
    CHECK(cu_mask_count({}) == 0);
    if (fails == 0) std::printf("cu_mask_test: ok\n");
    return fails == 0 ? 0 : 1;
}
