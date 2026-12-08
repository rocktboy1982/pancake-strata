#pragma once
// Host-only name-keyed resolution of hipBLASLt tuning-table rows (hipBLASLt program T2, STRATA_HIPBLASLT_NAMEKEY).  No HIP types in
// here: gemm.cu builds the catalog (one AlgoInfo per getAllAlgos entry: index, FNV-1a 64 of the SOLUTION name and of the KERNEL name)
// and this file decides which catalog entry a V3 row names, so the decisions are unit-tested without ROCm
// (tests/prefill/hipblaslt_names_test.cpp).
//
// Why the SOLUTION name: on ROCm 10.2.0 (hipBLASLt 1.5.0) the kernel name drops GSU / GSUC / GSUWGMRR / SU / SUM / SUS / WGM / WGMXCC,
// which the solution name keeps; two solutions with equal kernel names can differ in split-K and workgroup mapping.  The V3 row keys on
// the solution name hash; the kernel-name hash is kept for the report only and a kernel-only match is never used.
//
// Exactness class: E0 on a matching build (the index path picks the same solution); the name path only runs when the index does not
// name the tuned solution, so it changes which solution runs only where the index check failed (E1, last-bit differences possible).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace strata::prefill::hipblaslt {

// FNV-1a 64 of the whole string: the same function as `hl_h2h --dump-names` (prep/hl_h2h.cpp), so offline name dumps and V3 rows compare.
// NOTE: the offset basis 1469598103934665603 of hl_h2h is NOT the standard FNV-1a one (14695981039346656037 = 0xcbf29ce484222325: the
// prep constant lost its last digit).  It is kept on purpose: these hashes are only ever compared with hashes of this same function, and
// changing it would make every hl_h2h dump and every table written by this tool incomparable.  Do not "fix" one side only.
inline constexpr uint64_t kNameHashOffset = 1469598103934665603ull;
inline constexpr uint64_t kNameHashPrime = 1099511628211ull;
inline uint64_t fnv1a64(const std::string& s) {
    uint64_t v = kNameHashOffset;
    for (unsigned char c : s) {
        v ^= c;
        v *= kNameHashPrime;
    }
    return v;
}

// 16 lower-case hex digits, as the V3 file and `hl_h2h --dump-names` print a hash.
inline std::string hash16(uint64_t v) {
    static const char* digits = "0123456789abcdef";
    std::string s(16, '0');
    for (int i = 15; i >= 0; --i) {
        s[(size_t) i] = digits[v & 0xf];
        v >>= 4;
    }
    return s;
}

// Exactly 16 hex digits (either case).
inline bool parse_hash16(const std::string& s, uint64_t& out) {
    if (s.size() != 16) return false;
    uint64_t v = 0;
    for (char c : s) {
        int d;
        if (c >= '0' && c <= '9') d = c - '0';
        else if (c >= 'a' && c <= 'f') d = 10 + (c - 'a');
        else if (c >= 'A' && c <= 'F') d = 10 + (c - 'A');
        else return false;
        v = (v << 4) | (uint64_t) d;
    }
    out = v;
    return true;
}

struct AlgoInfo {
    int index = -1;
    uint64_t sol_hash = 0;
    uint64_t kern_hash = 0;
    std::string sol_name;   // kept for the log line; not part of the decision
};

// The catalog fingerprint: FNV-1a 64 over the sorted solution-name hashes (each hash as 8 little-endian bytes).  It identifies a
// build's solution set without a git commit; the index of an entry does not enter it, so a re-numbered but equal catalog has the same
// fingerprint only if the engine also verifies the sol_hash behind the index (it does: ByIndex checks it).
inline uint64_t catalog_hash(const std::vector<AlgoInfo>& catalog) {
    std::vector<uint64_t> sorted;
    sorted.reserve(catalog.size());
    for (const auto& a : catalog) sorted.push_back(a.sol_hash);
    std::sort(sorted.begin(), sorted.end());
    uint64_t v = kNameHashOffset;
    for (uint64_t x : sorted)
        for (int b = 0; b < 8; ++b) {
            v ^= (unsigned char) (x >> (8 * b));
            v *= kNameHashPrime;
        }
    return v;
}

// A measured, accuracy-passing candidate of one tuned case (tools/hip/tune_hipblaslt.cpp --format v3).
struct AltCandidate {
    float mean_ms = 0;
    size_t required_workspace = 0;
    uint64_t sol_hash = 0;
};

// The ranked alternates of a V3 row: up to two candidates of OTHER solutions, fastest first, within `alt_pct` percent of the winner's
// time, whose required workspace fits `workspace_cap`; one entry per distinct solution hash.  Missing alternates stay 0.
inline void rank_alternates(uint64_t winner_hash, float winner_ms, const std::vector<AltCandidate>& cands, double alt_pct,
                            size_t workspace_cap, uint64_t out[2]) {
    out[0] = out[1] = 0;
    std::vector<AltCandidate> ranked;
    for (const auto& c : cands)
        if (c.sol_hash != winner_hash && c.required_workspace <= workspace_cap && (double) c.mean_ms <= (double) winner_ms * (1.0 + alt_pct / 100.0))
            ranked.push_back(c);
    std::stable_sort(ranked.begin(), ranked.end(), [](const AltCandidate& x, const AltCandidate& y) { return x.mean_ms < y.mean_ms; });
    int n = 0;
    for (const auto& c : ranked) {
        if (n >= 2) break;
        if (n == 1 && c.sol_hash == out[0]) continue;
        out[n++] = c.sol_hash;
    }
}

enum class ResolveKind { ByIndex, ByName, ByAlt1, ByAlt2, Missing };

inline const char* resolve_kind_name(ResolveKind k) {
    switch (k) {
        case ResolveKind::ByIndex: return "index";
        case ResolveKind::ByName: return "name";
        case ResolveKind::ByAlt1: return "alt1";
        case ResolveKind::ByAlt2: return "alt2";
        default: return "missing";
    }
}

struct NameResolution {
    ResolveKind kind = ResolveKind::Missing;
    int index = -1;            // catalog index to run (-1: Missing)
    std::string reason;        // why the first choice was not used / why nothing was found ("" for ByIndex)
    // what went wrong with the first choice (for the engine's counters); all false for ByIndex
    bool index_moved = false;  // the tuned index now holds another solution
    bool ambiguous = false;    // a hash that must be unique appears more than once
    bool absent = false;       // the tuned solution is not in this build's catalog
    bool unusable = false;     // found, but refused the problem or needs more workspace than the engine has
};

// What the V3 row says about the tuned solution (a view of TuningRow; kept separate so this file does not need the table parser).
struct NameKeyRow {
    int solution_id = -1;
    uint64_t sol_hash = 0;
    uint64_t kern_hash = 0;
    uint64_t alt[2] = {0, 0};  // 0 = none
};

// `usable(info, why)`: the engine's last word on a candidate (matmulIsAlgoSupported at the actual T and required workspace <= the
// engine's workspace); empty function = every candidate is usable.
using UsableFn = std::function<bool(const AlgoInfo&, std::string& why)>;

inline std::string describe(const AlgoInfo& a) {
    return "index " + std::to_string(a.index) + " " + (a.sol_name.empty() ? hash16(a.sol_hash) : a.sol_name);
}

// Resolve a V3 row against the catalog of THIS build.  Order: winner by index (accepted only when the entry at that index has the
// row's solution hash and the hash is either unique in the catalog or the catalog fingerprint equals the table's), winner by name
// (exactly one catalog entry with that solution hash), alternate 1, alternate 2, Missing.  A hash found twice is refused, never
// guessed.  A kernel-hash-only match is never used.  `table_catalog_hash` is the header's cat_<dtype> (0 = unknown).
inline NameResolution resolve_by_name(const NameKeyRow& row, const std::vector<AlgoInfo>& catalog, uint64_t table_catalog_hash,
                                      const UsableFn& usable = {}) {
    NameResolution out;
    const bool same_catalog = table_catalog_hash != 0 && catalog_hash(catalog) == table_catalog_hash;
    const auto count_of = [&](uint64_t h) {
        size_t n = 0;
        for (const auto& a : catalog) n += (a.sol_hash == h) ? 1 : 0;
        return n;
    };
    const auto find_unique = [&](uint64_t h, const AlgoInfo*& hit) {   // 0 absent, 1 unique, 2 ambiguous
        size_t n = 0;
        for (const auto& a : catalog)
            if (a.sol_hash == h) {
                hit = &a;
                ++n;
            }
        return n == 0 ? 0 : n == 1 ? 1 : 2;
    };
    const auto try_usable = [&](const AlgoInfo& a, std::string& why) {
        if (!usable) return true;
        return usable(a, why);
    };
    const auto note = [&](const std::string& s) { out.reason += (out.reason.empty() ? "" : "; ") + s; };

    if (row.sol_hash != 0) {
        // (1) the tuned index, when it still names the tuned solution
        for (const auto& a : catalog) {
            if (a.index != row.solution_id) continue;
            if (a.sol_hash != row.sol_hash) {
                out.index_moved = true;
                note("index " + std::to_string(row.solution_id) + " is now " + describe(a) + ", not the tuned solution " +
                     hash16(row.sol_hash) + (a.kern_hash == row.kern_hash ? " (kernel name equal, solution parameters differ)" : ""));
                break;
            }
            if (same_catalog || count_of(row.sol_hash) == 1) {
                std::string why;
                if (try_usable(a, why)) {
                    out.kind = ResolveKind::ByIndex;
                    out.index = a.index;
                    out.reason.clear();
                    return out;
                }
                out.unusable = true;
                note("tuned solution unusable: " + why);
                goto alternates;   // the tuned solution is here and refused the problem: by name would find the same entry
            }
            break;   // equal hash at several indices and a different catalog: decided by name below (which refuses the ambiguity)
        }
        // (2) the tuned solution by name
        {
            const AlgoInfo* hit = nullptr;
            const int found = find_unique(row.sol_hash, hit);
            if (found == 1) {
                std::string why;
                if (try_usable(*hit, why)) {
                    out.kind = ResolveKind::ByName;
                    out.index = hit->index;
                    return out;
                }
                out.unusable = true;
                note("tuned solution unusable: " + why);
            } else if (found == 2) {
                out.ambiguous = true;
                note("tuned solution name " + hash16(row.sol_hash) + " appears more than once in the catalog (ambiguous, refused)");
            } else {
                out.absent = true;
                note("tuned solution " + hash16(row.sol_hash) + " is not in this build's catalog");
            }
        }
    } else {
        note("row has no solution hash");
    }
alternates:
    for (int i = 0; i < 2; ++i) {
        if (row.alt[i] == 0) continue;
        const AlgoInfo* hit = nullptr;
        const int found = find_unique(row.alt[i], hit);
        if (found == 2) {
            note("alt" + std::to_string(i + 1) + " ambiguous (refused)");
            continue;
        }
        if (found == 0) {
            note("alt" + std::to_string(i + 1) + " absent");
            continue;
        }
        std::string why;
        if (!try_usable(*hit, why)) {
            note("alt" + std::to_string(i + 1) + " unusable: " + why);
            continue;
        }
        out.kind = i == 0 ? ResolveKind::ByAlt1 : ResolveKind::ByAlt2;
        out.index = hit->index;
        return out;
    }
    out.kind = ResolveKind::Missing;
    out.index = -1;
    return out;
}

}  // namespace strata::prefill::hipblaslt
