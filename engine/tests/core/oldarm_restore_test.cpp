// tests/core/oldarm_restore_test.cpp - STRATA_OLDARM_RESTORE: the level parse and the switch table (header-only, no GPU).
// Default (unset, empty, 0, junk) = no switch at all; level 1 = three switches, level 2 = eight; only a discrete RDNA3 card gets any.
#include "strata/core/oldarm_restore.hpp"

#include <algorithm>
#include <cstdio>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static bool has(const std::vector<std::pair<std::string, std::string>>& t, const char* k, const char* v) {
    return std::any_of(t.begin(), t.end(), [&](const auto& kv) { return kv.first == k && kv.second == v; });
}

int main() {
    using namespace strata::core;
    CHECK(oldarm_restore_level(nullptr) == 0);
    CHECK(oldarm_restore_level("") == 0);
    CHECK(oldarm_restore_level("0") == 0);
    CHECK(oldarm_restore_level("off") == 0);
    CHECK(oldarm_restore_level("-1") == 0);
    CHECK(oldarm_restore_level("1") == 1);
    CHECK(oldarm_restore_level("2") == 2);
    CHECK(oldarm_restore_level("9") == 2);
    for (const char* a : {"gfx1100", "gfx1101", "gfx1102", "gfx1151", "gfx1201", "gfx906", "gfx1100:sramecc-:xnack-"})
        CHECK(oldarm_restore_env(a, 0).empty());
    CHECK(oldarm_restore_env(nullptr, 2).empty());
    for (const char* a : {"gfx1100", "gfx1101", "gfx1102", "gfx1100:sramecc-:xnack-"}) {
        const auto t1 = oldarm_restore_env(a, 1);
        CHECK(t1.size() == 3);
        CHECK(has(t1, "STRATA_EXCHANGE_ROTATE", "1"));
        CHECK(has(t1, "STRATA_VERIFY_QDEDUP", "1"));
        CHECK(has(t1, "STRATA_FUSE_CONVAB", "1"));
        const auto t2 = oldarm_restore_env(a, 2);
        CHECK(t2.size() == 8);
        CHECK(has(t2, "STRATA_GDN_CHUNKED", "1"));
        CHECK(has(t2, "STRATA_PREFILL_CPU_SHARE", "0.6"));
        CHECK(has(t2, "STRATA_PREFILL_CPU_SHARE_MAX", "4096"));
        CHECK(has(t2, "STRATA_STAGER_RING", "64"));
        CHECK(has(t2, "STRATA_ADAPT_OVERLAP", "1"));
        for (const auto& kv : t1) CHECK(has(t2, kv.first.c_str(), kv.second.c_str()));
    }
    for (const char* a : {"gfx1151", "gfx1103", "gfx1150", "gfx1200", "gfx1201", "gfx906", "gfx90a", "sm_75", ""})
        for (int l = 1; l <= 2; ++l) CHECK(oldarm_restore_env(a, l).empty());
    // never a key that STRATA_PREFILL_RESTORE sets, nor the documented left-outs
    for (const auto& kv : oldarm_restore_env("gfx1100", 2)) {
        for (const char* k : {"STRATA_PREFILL_RING", "STRATA_PF_GROUP_SCRATCH", "STRATA_PF_HC_REGION", "STRATA_QSA_ROWS", "STRATA_KV_PREFETCH",
                              "STRATA_KV_HOST_DMA", "STRATA_PROMPT_ATTN_IMMA", "STRATA_PF_HCDOWN", "STRATA_POOL_FUSE_PHASES", "STRATA_ATTN_DAILY"})
            CHECK(kv.first != k);
    }
    if (fails == 0) std::printf("oldarm_restore_test: ok\n");
    return fails == 0 ? 0 : 1;
}
