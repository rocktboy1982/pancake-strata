// Host test of q4_limits.hpp (no GPU): the RAM budget rule and the shared-memory decision of the GDN chunk path.
#include "q4_limits.hpp"

#include <cstdio>

using namespace strata::q4lite;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
    const uint64_t GiB = 1ull << 30, MiB = 1ull << 20;
    // >= 16 GiB machines: unchanged (phys - 10 GiB), e.g. the 64 GiB box
    CHECK(auto_ram_budget_bytes(64 * GiB) == 54 * GiB);
    CHECK(auto_ram_budget_bytes(32 * GiB) == 22 * GiB);
    CHECK(auto_ram_budget_bytes(16 * GiB) == 6 * GiB);
    CHECK(auto_ram_budget_bytes(14 * GiB + 1) == 4 * GiB + 1);
    for (uint64_t g = 15; g <= 256; ++g) CHECK(auto_ram_budget_bytes(g * GiB) == (g - 10) * GiB);
    // small machines: bounded, never 0
    CHECK(auto_ram_budget_bytes(14 * GiB) == 2 * GiB);
    CHECK(auto_ram_budget_bytes(13 * GiB + 900 * MiB) == 2 * GiB);   // the 13.9 GB laptop
    CHECK(auto_ram_budget_bytes(8 * GiB) == 2 * GiB);
    CHECK(auto_ram_budget_bytes(6 * GiB) == 1536 * MiB);
    CHECK(auto_ram_budget_bytes(4 * GiB) == 1 * GiB);
    CHECK(auto_ram_budget_bytes(2 * GiB) == 1 * GiB);
    CHECK(auto_ram_budget_bytes(0) == 1 * GiB);
    for (uint64_t m = 0; m <= 14 * 1024; m += 64) { const uint64_t b = auto_ram_budget_bytes(m * MiB); CHECK(b >= 1 * GiB && b <= 2 * GiB); }
    // the chunk kernel needs 66048 B
    CHECK(!gdn_chunk_smem_fits(66048, 65536));    // sm_75
    CHECK(gdn_chunk_smem_fits(66048, 101376));    // sm_86 / sm_89 (99 KiB)
    CHECK(gdn_chunk_smem_fits(66048, 166912));    // sm_80 (163 KiB)
    CHECK(gdn_chunk_smem_fits(66048, 232448));    // sm_90 (227 KiB)
    CHECK(gdn_chunk_smem_fits(66048, 98304));     // sm_70 (96 KiB)
    CHECK(!gdn_chunk_smem_fits(66048, 49152));    // Pascal (48 KiB)
    CHECK(gdn_chunk_smem_fits(66048, 66048));
    CHECK(gdn_chunk_smem_fits(66048, 0));         // unknown: unchanged
    std::printf(fails ? "q4_limits_test: %d FAILED\n" : "q4_limits_test: all passed\n", fails);
    return fails ? 1 : 0;
}
