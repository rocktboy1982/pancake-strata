// tests/prefill/prefill_restore_test.cpp - STRATA_PREFILL_RESTORE: the level parse and the switch table (header-only, no GPU).
// Default (unset, empty, 0, junk) = no switch at all; level 1 = six switches, level 2 = eight; only a discrete RDNA3 card gets any.
#include "strata/prefill/prefill_restore.hpp"

#include <algorithm>
#include <cstdio>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static bool has(const std::vector<std::pair<std::string, std::string>>& t, const char* k, const char* v) {
    return std::any_of(t.begin(), t.end(), [&](const auto& kv) { return kv.first == k && kv.second == v; });
}

int main() {
    using namespace strata::prefill;
    // the parse: only a leading digit counts; 0 and anything else is off
    CHECK(prefill_restore_level(nullptr) == 0);
    CHECK(prefill_restore_level("") == 0);
    CHECK(prefill_restore_level("0") == 0);
    CHECK(prefill_restore_level("off") == 0);
    CHECK(prefill_restore_level("-1") == 0);
    CHECK(prefill_restore_level("1") == 1);
    CHECK(prefill_restore_level("2") == 2);
    CHECK(prefill_restore_level("7") == 2);

    // level 0 is empty on every card: the default path adds nothing
    for (const char* a : {"gfx1100", "gfx1101", "gfx1102", "gfx1151", "gfx1201", "gfx906", "gfx1100:sramecc-:xnack-"})
        CHECK(prefill_restore_env(a, 0).empty());
    CHECK(prefill_restore_env(nullptr, 2).empty());

    // level 1 and 2 on the discrete RDNA3 family (with and without the feature suffix of gcnArchName)
    for (const char* a : {"gfx1100", "gfx1101", "gfx1102", "gfx1100:sramecc-:xnack-"}) {
        const auto t1 = prefill_restore_env(a, 1);
        CHECK(t1.size() == 6);
        CHECK(has(t1, "STRATA_PREFILL_RING", "192"));
        CHECK(has(t1, "STRATA_PF_GROUP_SCRATCH", "1"));
        CHECK(has(t1, "STRATA_PF_HC_REGION", "1"));
        CHECK(has(t1, "STRATA_QSA_ROWS", "1"));
        CHECK(has(t1, "STRATA_KV_PREFETCH", "1"));
        CHECK(has(t1, "STRATA_KV_HOST_DMA", "1"));
        CHECK(!has(t1, "STRATA_PROMPT_ATTN_IMMA", "1"));   // the two that change rounding are level 2 only
        CHECK(!has(t1, "STRATA_PF_HCDOWN", "1"));
        const auto t2 = prefill_restore_env(a, 2);
        CHECK(t2.size() == 8);
        CHECK(has(t2, "STRATA_PROMPT_ATTN_IMMA", "1"));
        CHECK(has(t2, "STRATA_PF_HCDOWN", "1"));
        for (const auto& kv : t1) CHECK(has(t2, kv.first.c_str(), kv.second.c_str()));   // level 2 contains level 1
    }

    // never on another card: the iGPUs, RDNA4, Vega and a missing name get nothing at any level
    for (const char* a : {"gfx1151", "gfx1103", "gfx1150", "gfx1200", "gfx1201", "gfx906", "gfx90a", "sm_75", ""})
        for (int l = 1; l <= 2; ++l) CHECK(prefill_restore_env(a, l).empty());

    // the table never carries a value that STRATA_STAGER_RING / PF_F16 / GPU_MAX_HW_QUEUES would pin (documented as left out)
    for (const auto& kv : prefill_restore_env("gfx1100", 2))
        CHECK(kv.first != "STRATA_STAGER_RING" && kv.first != "STRATA_PF_F16" && kv.first != "GPU_MAX_HW_QUEUES");

    if (fails == 0) std::printf("prefill_restore_test: ok\n");
    return fails == 0 ? 0 : 1;
}
