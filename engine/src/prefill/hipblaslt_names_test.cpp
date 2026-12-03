// src/prefill/hipblaslt_names_test.cpp - host-only test of hipblaslt_names.hpp (hipBLASLt program T2, STRATA_HIPBLASLT_NAMEKEY): the
// FNV-1a hash, the catalog fingerprint and resolve_by_name().  No GPU, no ROCm.  What it does NOT cover: the real getAllAlgos /
// getAlgosFromIndex / matmulIsAlgoSupported adapter in gemm.cu (box only).
#include "hipblaslt_names.hpp"
#include "hipblaslt_policy.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace strata::prefill::hipblaslt;

static int g_fails = 0;
static int g_total = 0;
#define CHECK(c) do { ++g_total; if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_fails; } } while (0)

namespace {

// a catalog entry whose kernel name is the solution name minus its WGM token (the measured shape of the 10.2.0 names)
AlgoInfo entry(int index, const std::string& sol, const std::string& kern) {
    AlgoInfo a;
    a.index = index;
    a.sol_name = sol;
    a.sol_hash = fnv1a64(sol);
    a.kern_hash = fnv1a64(kern);
    return a;
}

std::vector<AlgoInfo> base_catalog(int shift = 0) {
    std::vector<AlgoInfo> c;
    c.push_back(entry(969 + shift, "Cijk_MT96x96x32_GSU1_WGM8_A", "Cijk_MT96x96x32_A"));
    c.push_back(entry(970 + shift, "Cijk_MT96x96x32_GSU1_WGM4_A", "Cijk_MT96x96x32_A"));   // same kernel name, other WGM
    c.push_back(entry(971 + shift, "Cijk_MT128x96x32_GSU1_WGM8_B", "Cijk_MT128x96x32_B"));
    c.push_back(entry(981 + shift, "Cijk_MT64x64x32_GSU1_WGM8_C", "Cijk_MT64x64x32_C"));
    return c;
}

NameKeyRow row_for(const std::vector<AlgoInfo>& c, size_t winner, int alt1 = -1, int alt2 = -1) {
    NameKeyRow r;
    r.solution_id = c[winner].index;
    r.sol_hash = c[winner].sol_hash;
    r.kern_hash = c[winner].kern_hash;
    if (alt1 >= 0) r.alt[0] = c[(size_t) alt1].sol_hash;
    if (alt2 >= 0) r.alt[1] = c[(size_t) alt2].sol_hash;
    return r;
}

}  // namespace

int main() {
    // fnv1a64: the function of hl_h2h --dump-names, offset basis 1469598103934665603 (NOT the standard FNV one: see hipblaslt_names.hpp).
    // Reference values computed independently (python, same constants).
    CHECK(fnv1a64("") == 0x14650fb0739d0383ull);
    CHECK(fnv1a64("a") == 0x44bd8ad473cd9906ull);
    CHECK(fnv1a64("foobar") == 0x88fad7c0a8ff07f2ull);
    CHECK(hash16(0x1ull) == "0000000000000001");
    CHECK(hash16(0x44bd8ad473cd9906ull) == "44bd8ad473cd9906");
    uint64_t v = 0;
    CHECK(parse_hash16("44bd8ad473cd9906", v) && v == 0x44bd8ad473cd9906ull);
    CHECK(parse_hash16("44BD8AD473CD9906", v) && v == 0x44bd8ad473cd9906ull);
    CHECK(!parse_hash16("44bd8ad473cd990", v));      // 15 digits
    CHECK(!parse_hash16("44bd8ad473cd99066", v));    // 17 digits
    CHECK(!parse_hash16("44bd8ad473cd990g", v));     // not hex
    CHECK(!parse_hash16("", v));

    // catalog_hash: order does not matter, content does, the index does not enter
    {
        auto a = base_catalog();
        auto b = a;
        std::swap(b[0], b[3]);
        CHECK(catalog_hash(a) == catalog_hash(b));
        CHECK(catalog_hash(a) == catalog_hash(base_catalog(3)));        // indices shifted: same solution set
        auto c = a;
        c.pop_back();
        CHECK(catalog_hash(a) != catalog_hash(c));
        auto d = a;
        d[1] = entry(970, "Cijk_MT96x96x32_GSU1_WGM2_A", "Cijk_MT96x96x32_A");
        CHECK(catalog_hash(a) != catalog_hash(d));
        CHECK(catalog_hash({}) == kNameHashOffset);
    }

    // identical catalog -> ByIndex
    {
        const auto c = base_catalog();
        const auto r = resolve_by_name(row_for(c, 2), c, catalog_hash(c));
        CHECK(r.kind == ResolveKind::ByIndex && r.index == 971 && r.reason.empty());
    }
    // identical catalog but the table's fingerprint unknown (0): unique hash, still ByIndex
    {
        const auto c = base_catalog();
        const auto r = resolve_by_name(row_for(c, 0), c, 0);
        CHECK(r.kind == ResolveKind::ByIndex && r.index == 969);
    }
    // all indices shifted +3 -> ByName (the tuned index now names another solution or nothing)
    {
        const auto tuned = base_catalog();
        const auto now = base_catalog(3);
        const auto r = resolve_by_name(row_for(tuned, 2), now, catalog_hash(tuned));
        CHECK(r.kind == ResolveKind::ByName && r.index == 974);
        CHECK(r.index != 971);
        CHECK(!r.index_moved);   // the shifted catalog has no entry at 971 at all, so nothing "moved into" the tuned slot
    }
    // shifted +3 where the old index lands on ANOTHER solution of the new catalog: moved, found by name
    {
        const auto tuned = base_catalog();
        auto now = base_catalog(0);
        std::swap(now[0].index, now[2].index);    // 969 <-> 971 swapped between solutions
        const auto r = resolve_by_name(row_for(tuned, 0), now, catalog_hash(tuned));
        CHECK(r.kind == ResolveKind::ByName && r.index == 971);
        CHECK(r.index_moved);
        CHECK(r.reason.find("now") != std::string::npos || r.reason.empty());
    }
    // solution renamed only in WGM (kernel hash equal, solution hash differs): NOT accepted, the alternate is used
    {
        const auto tuned = base_catalog();
        auto now = base_catalog();
        now[0] = entry(969, "Cijk_MT96x96x32_GSU1_WGM2_A", "Cijk_MT96x96x32_A");   // kernel name equal, WGM differs
        CHECK(now[0].kern_hash == tuned[0].kern_hash && now[0].sol_hash != tuned[0].sol_hash);
        auto r = resolve_by_name(row_for(tuned, 0), now, catalog_hash(tuned));
        CHECK(r.kind == ResolveKind::Missing && r.index == -1);
        CHECK(r.index_moved && r.absent);
        CHECK(r.reason.find("kernel name equal") != std::string::npos);
        r = resolve_by_name(row_for(tuned, 0, 2), now, catalog_hash(tuned));        // alt1 = solution at 971
        CHECK(r.kind == ResolveKind::ByAlt1 && r.index == 971);
    }
    // winner missing, alt1 absent too, alt2 present -> ByAlt2
    {
        const auto tuned = base_catalog();
        auto now = tuned;
        now.erase(now.begin());                  // winner (969) gone
        now.erase(now.begin() + 2);              // 981 (alt1) gone; 970 and 971 remain
        auto r = resolve_by_name(row_for(tuned, 0, 3, 2), now, catalog_hash(tuned));
        CHECK(r.kind == ResolveKind::ByAlt2 && r.index == 971);
        r = resolve_by_name(row_for(tuned, 0, 2), now, catalog_hash(tuned));
        CHECK(r.kind == ResolveKind::ByAlt1 && r.index == 971);
    }
    // nothing present -> Missing
    {
        const auto tuned = base_catalog();
        std::vector<AlgoInfo> other;
        other.push_back(entry(1, "Cijk_MT32x32x32_Z", "Cijk_MT32x32x32_Z"));
        const auto r = resolve_by_name(row_for(tuned, 0, 1, 2), other, catalog_hash(tuned));
        CHECK(r.kind == ResolveKind::Missing && r.index == -1 && r.absent);
        const auto none = resolve_by_name(row_for(tuned, 0), {}, catalog_hash(tuned));
        CHECK(none.kind == ResolveKind::Missing);
    }
    // two catalog entries with equal sol_hash: ambiguity is refused, never guessed
    {
        const auto tuned = base_catalog();
        auto now = tuned;
        now.push_back(entry(1500, tuned[2].sol_name, "Cijk_MT128x96x32_B"));     // the same solution name at a second index
        const auto fp = catalog_hash(tuned);
        auto r = resolve_by_name(row_for(tuned, 2), now, fp);                     // catalog differs from the table's: not a same-build match
        CHECK(r.kind == ResolveKind::Missing && r.ambiguous);
        // the same duplicate on a build whose fingerprint equals the table's (the table was tuned on exactly this catalog): the index stands
        const auto r2 = resolve_by_name(row_for(now, 2), now, catalog_hash(now));
        CHECK(r2.kind == ResolveKind::ByIndex && r2.index == 971);
        // a moved index into a duplicated name is still refused
        auto moved = now;
        moved[2].index = 4000;
        const auto r3 = resolve_by_name(row_for(tuned, 2), moved, fp);
        CHECK(r3.kind == ResolveKind::Missing && r3.ambiguous);
        // an ambiguous winner with a clean alternate: the alternate is used
        const auto r4 = resolve_by_name(row_for(tuned, 2, 0), now, fp);
        CHECK(r4.kind == ResolveKind::ByAlt1 && r4.index == 969);
    }
    // workspace over the cap (the engine's usable() says no) -> next alternate
    {
        const auto c = base_catalog();
        NameKeyRow row = row_for(c, 0, 1, 2);
        int asked = 0;
        const UsableFn usable = [&](const AlgoInfo& a, std::string& why) {
            ++asked;
            if (a.index == 969) { why = "needs workspace 99 > engine workspace 32"; return false; }
            return true;
        };
        const auto r = resolve_by_name(row, c, catalog_hash(c), usable);
        CHECK(r.kind == ResolveKind::ByAlt1 && r.index == 970 && r.unusable);
        CHECK(r.reason.find("workspace") != std::string::npos || r.reason.empty() == false);
        CHECK(asked == 2);                                                       // the tuned index once (it is the by-name hit too), then alt1
        // everything unusable -> Missing
        const UsableFn none = [](const AlgoInfo&, std::string& why) { why = "rejects"; return false; };
        const auto r2 = resolve_by_name(row, c, catalog_hash(c), none);
        CHECK(r2.kind == ResolveKind::Missing && r2.unusable);
        // alt2 when alt1 is unusable too
        const UsableFn only971 = [](const AlgoInfo& a, std::string& why) { if (a.index == 971) return true; why = "rejects"; return false; };
        NameKeyRow row3 = row_for(c, 0, 1, 2);
        const auto r3 = resolve_by_name(row3, c, catalog_hash(c), only971);
        CHECK(r3.kind == ResolveKind::ByAlt2 && r3.index == 971);
    }
    // a row without a solution hash never resolves by name
    {
        const auto c = base_catalog();
        NameKeyRow row;
        row.solution_id = 969;
        const auto r = resolve_by_name(row, c, catalog_hash(c));
        CHECK(r.kind == ResolveKind::Missing);
    }
    // kernel-hash-only match is never used
    {
        const auto c = base_catalog();
        NameKeyRow row;
        row.solution_id = 969;
        row.sol_hash = fnv1a64("Cijk_MT96x96x32_GSU1_WGM16_A");                 // nothing like it
        row.kern_hash = c[0].kern_hash;                                          // but the kernel name exists
        const auto r = resolve_by_name(row, c, catalog_hash(c));
        CHECK(r.kind == ResolveKind::Missing && r.index == -1);
    }

    // rank_alternates (the tuner's alternates): fastest first, within the percentage, other solutions only, workspace cap, distinct, max two
    {
        const std::vector<AltCandidate> cands = {
            {1.00f, 0, 10}, {1.01f, 0, 11}, {1.02f, 0, 12}, {1.025f, 0, 13}, {1.01f, 0, 11} /* duplicate hash */, {1.5f, 0, 14}, {1.005f, 99, 15}};
        uint64_t alt[2];
        rank_alternates(10, 1.00f, cands, 3.0, 32, alt);
        CHECK(alt[0] == 15 || alt[0] == 11);   // 15 is over the workspace cap of 32 and must not appear
        CHECK(alt[0] == 11 && alt[1] == 12);   // 1.01 then 1.02; the duplicate 11 and the third within 3 % (13) are dropped
        rank_alternates(10, 1.00f, cands, 3.0, 1000, alt);
        CHECK(alt[0] == 15 && alt[1] == 11);   // with a big cap the 1.005 candidate ranks first
        rank_alternates(10, 1.00f, cands, 0.0, 32, alt);
        CHECK(alt[0] == 0 && alt[1] == 0);     // 0 percent: nothing strictly within
        rank_alternates(10, 1.00f, cands, 3.0, 32, alt);
        rank_alternates(99, 1.00f, {}, 3.0, 32, alt);
        CHECK(alt[0] == 0 && alt[1] == 0);     // no candidates
        // the winner's own hash never ranks as an alternate even when listed twice
        const std::vector<AltCandidate> only = {{1.0f, 0, 10}, {1.0f, 0, 10}};
        rank_alternates(10, 1.0f, only, 3.0, 32, alt);
        CHECK(alt[0] == 0 && alt[1] == 0);
        // exactly one alternate
        const std::vector<AltCandidate> one = {{1.0f, 0, 10}, {1.02f, 0, 20}, {1.2f, 0, 30}};
        rank_alternates(10, 1.0f, one, 3.0, 32, alt);
        CHECK(alt[0] == 20 && alt[1] == 0);
    }

    // the switch: default off, one spelling set (the default path is untouched without it)
    {
        const auto off = Switches::from_env([](const char*) -> const char* { return nullptr; });
        CHECK(!off.namekey);
        const auto on = Switches::from_env([](const char* n) -> const char* {
            return std::string(n) == "STRATA_HIPBLASLT_NAMEKEY" ? "1" : nullptr;
        });
        CHECK(on.namekey);
        const auto zero = Switches::from_env([](const char* n) -> const char* {
            return std::string(n) == "STRATA_HIPBLASLT_NAMEKEY" ? "0" : nullptr;
        });
        CHECK(!zero.namekey);
    }

    std::printf("hipblaslt_names_test: %d checks, %d failed\n", g_total, g_fails);
    return g_fails == 0 ? 0 : 1;
}
