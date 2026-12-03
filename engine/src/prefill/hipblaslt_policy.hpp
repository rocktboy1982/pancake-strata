#pragma once
// Host-only policy layer of the hipBLASLt prompt-GEMM path (LEADS.md Part T, leads T2, T3, T4).  No HIP types in here: the engine
// (src/prefill/gemm.cu) supplies the library behind two thin interfaces and this file decides, so the decisions are unit-tested on a
// machine without ROCm (tests/prefill/hipblaslt_policy_test.cpp).
//
//   T2  table lookup by <arch>-hipblaslt-<hipBLASLt version>: a miss is said loudly (the key looked for, the keys found);
//       STRATA_HIPBLASLT_TABLE_STRICT=1 refuses to start instead; STRATA_HIPBLASLT_TABLE_NEAREST=1 takes the nearest OLDER table of
//       the same card.  Both default off: without them the engine falls back to plain hipBLASEx exactly as before, only louder.
//   T3  STRATA_HIPBLASLT_HEURISTIC=1 (default off): a call the table does not cover is asked of hipblasLtMatmulAlgoGetHeuristic
//       (STRATA_HIPBLASLT_HEURISTIC_COUNT candidates, default 1 = the top one); pick_heuristic() chooses among what came back.
//   T4  STRATA_HIPBLASLT_WARMUP=1 (default off): the table's shapes are run once at engine start so the library unpacks its
//       compressed solution catalogs before the first request; warm_plan() picks the shapes, run_warmup() runs and times them.
//   T3  (program item T3, table health; exactness E0: reporting and refusal only, no arithmetic changes)
//       STRATA_HIPBLASLT_REPORT=1 (default off): every table row is resolved once at start and ONE line says how many were applied or
//       rejected and why (build_report / report_line); STRATA_HIPBLASLT_TABLE_STRICT=2 refuses to start when a row was rejected
//       (decide_strict; hipblaslt_autotune.hpp decide_strict_autotune when T5 covers rejected rows), STRATA_HIPBLASLT_TABLE_MIN_APPLIED=<pct> is the softer rule; the exit summary carries a per-shape launch
//       census (Census).  The pure decisions are here so the host test covers them.
#include "hipblaslt_tuning.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace strata::prefill::hipblaslt {

using EnvGetter = std::function<const char*(const char*)>;

inline EnvGetter process_env() {
#if defined(_MSC_VER)
#pragma warning(suppress : 4996)
#endif
    return [](const char* name) { return std::getenv(name); };
}

// A default-off switch: on for 1 / on / true / yes (any case), off for unset, empty, 0, off, false, no and anything else.
inline bool switch_on(const char* v) {
    if (v == nullptr) return false;
    std::string s(v);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return s == "1" || s == "on" || s == "true" || s == "yes";
}

// A value that clearly says "off": 0, off, false, no (any case).  Used to tell a junk value from an explicit off.
inline bool switch_word_off(const char* v) {
    if (v == nullptr) return true;
    std::string s(v);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return s.empty() || s == "0" || s == "off" || s == "false" || s == "no";
}

struct Switches {
    bool strict = false;                       // STRATA_HIPBLASLT_TABLE_STRICT (1 or 2): refuse to start without a table
    bool strict2 = false;                      // STRATA_HIPBLASLT_TABLE_STRICT=2: also refuse when a table row is rejected (needs the REPORT pass)
    bool report = false;                       // STRATA_HIPBLASLT_REPORT: resolve every row at start, one report line, census at exit
    int min_applied_pct = 0;                   // STRATA_HIPBLASLT_TABLE_MIN_APPLIED: refuse when applied rows < this percent (0 = off)
    bool nearest = false;                      // STRATA_HIPBLASLT_TABLE_NEAREST
    bool heuristic = false;                    // STRATA_HIPBLASLT_HEURISTIC
    int heuristic_count = 1;                   // STRATA_HIPBLASLT_HEURISTIC_COUNT, 1..kMaxHeuristicCount
    bool warmup = false;                       // STRATA_HIPBLASLT_WARMUP
    uint64_t warmup_max_bytes = 768ull << 20;  // STRATA_HIPBLASLT_WARMUP_MAX_MIB: device bytes the warm-up may allocate
    bool namekey = false;                      // STRATA_HIPBLASLT_NAMEKEY (hipBLASLt program T2: V3 rows resolved by solution-name hash)
    std::string note;                          // a value that was not understood (the caller prints it)

    static constexpr int kMaxHeuristicCount = 32;

    static Switches from_env(const EnvGetter& get) {
        Switches s;
        if (const char* st = get("STRATA_HIPBLASLT_TABLE_STRICT"); st != nullptr && std::string(st) == "2") {
            s.strict = true;
            s.strict2 = true;
        } else {
            s.strict = switch_on(st);
            if (st != nullptr && *st && !s.strict && !switch_word_off(st))
                s.note += std::string("STRATA_HIPBLASLT_TABLE_STRICT=") + st + " is not 0, 1 or 2; strict stays off. ";
        }
        s.report = switch_on(get("STRATA_HIPBLASLT_REPORT"));
        if (const char* r = get("STRATA_HIPBLASLT_REPORT"); r != nullptr && *r && !s.report && !switch_word_off(r))
            s.note += std::string("STRATA_HIPBLASLT_REPORT=") + r + " is not 0 or 1; the report stays off. ";
        if (const char* m = get("STRATA_HIPBLASLT_TABLE_MIN_APPLIED"); m != nullptr && *m) {
            char* end = nullptr;
            const long v = std::strtol(m, &end, 10);
            if (end == m || *end || v < 0 || v > 100)
                s.note += std::string("STRATA_HIPBLASLT_TABLE_MIN_APPLIED=") + m + " is not 0..100; the rule stays off. ";
            else
                s.min_applied_pct = (int) v;
        }
        s.nearest = switch_on(get("STRATA_HIPBLASLT_TABLE_NEAREST"));
        s.heuristic = switch_on(get("STRATA_HIPBLASLT_HEURISTIC"));
        s.warmup = switch_on(get("STRATA_HIPBLASLT_WARMUP"));
        s.namekey = switch_on(get("STRATA_HIPBLASLT_NAMEKEY"));
        if (const char* c = get("STRATA_HIPBLASLT_HEURISTIC_COUNT"); c != nullptr && *c) {
            char* end = nullptr;
            const long v = std::strtol(c, &end, 10);
            if (end == c || *end || v < 1 || v > kMaxHeuristicCount)
                s.note += std::string("STRATA_HIPBLASLT_HEURISTIC_COUNT=") + c + " is not 1.." +
                          std::to_string(kMaxHeuristicCount) + "; using 1. ";
            else
                s.heuristic_count = (int) v;
        }
        if (const char* m = get("STRATA_HIPBLASLT_WARMUP_MAX_MIB"); m != nullptr && *m) {
            char* end = nullptr;
            const long long v = std::strtoll(m, &end, 10);
            if (end == m || *end || v < 1 || v > (1ll << 20))
                s.note += std::string("STRATA_HIPBLASLT_WARMUP_MAX_MIB=") + m + " is not a number of MiB; using 768. ";
            else
                s.warmup_max_bytes = (uint64_t) v << 20;
        }
        return s;
    }
};

// ---------------------------------------------------------------------------------------------------------------- T2: table lookup

inline std::string table_key(const std::string& arch, int version) {
    return arch + "-hipblaslt-" + std::to_string(version);
}

struct TableName {
    std::string arch;
    int version = 0;
};

// "<arch>-hipblaslt-<version>.txt" -> arch, version.  False for any other name.
inline bool parse_table_name(const std::string& file, TableName& out) {
    static const std::string mid = "-hipblaslt-";
    static const std::string ext = ".txt";
    const auto m = file.find(mid);
    if (m == std::string::npos || m == 0 || file.size() <= ext.size() ||
        file.compare(file.size() - ext.size(), ext.size(), ext) != 0)
        return false;
    const std::string digits = file.substr(m + mid.size(), file.size() - ext.size() - (m + mid.size()));
    if (digits.empty() || digits.size() > 9 || digits.find_first_not_of("0123456789") != std::string::npos) return false;
    out.arch = file.substr(0, m);
    out.version = std::atoi(digits.c_str());
    return true;
}

// The file names in a tuning folder (empty when the folder is missing).
inline std::vector<std::string> list_table_names(const std::string& dir) {
    std::vector<std::string> names;
    std::error_code ec;
    for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code e2;
        if (it->is_regular_file(e2)) names.push_back(it->path().filename().string());
    }
    std::sort(names.begin(), names.end());
    return names;
}

enum class TableMatch { Exact, Nearest, Missing };

struct TablePlan {
    TableMatch match = TableMatch::Missing;
    std::string file;                      // the file name to load (Exact, Nearest)
    int version = 0;                       // the version of that file
    bool same_arch_other_version = false;  // Missing, but this card has tables for other versions: the upgrade-drift case
    std::vector<std::string> found_keys;   // every <arch>-hipblaslt-<version> in the folder
    std::string message;                   // what to print ("" for an Exact match)
};

inline std::string join_keys(const std::vector<std::string>& keys) {
    if (keys.empty()) return "none";
    std::string s;
    for (const auto& k : keys) s += (s.empty() ? "" : ", ") + k;
    return s;
}

// The loud line for a table that does not load: the key looked for, the keys found, what the engine does instead.
// `reason` is the loader's own error for an explicit STRATA_HIPBLASLT_TUNING file ("" for a folder miss).
inline std::string no_table_message(const std::string& arch, int version, const std::vector<std::string>& found,
                                    const Switches& sw, const std::string& reason, bool drift) {
    std::string m = std::string(drift || !reason.empty() ? "WARNING: " : "note: ") + "no hipBLASLt tuning table for key " +
                    table_key(arch, version) + " (looked for " + table_key(arch, version) + ".txt";
    m += reason.empty() ? ")" : "; " + reason + ")";
    m += "; keys found: " + join_keys(found) + ". ";
    if (sw.strict)
        m += "STRATA_HIPBLASLT_TABLE_STRICT=1: refusing to start.";
    else if (sw.heuristic)
        m += "STRATA_HIPBLASLT_HEURISTIC=1: the prompt GEMMs use hipBLASLt's own heuristic choice.";
    else
        m += "The prompt GEMMs run on plain hipBLASEx (the T-096 gap, about -28% prompt speed with a table on 100401). "
             "Tune a table for this key (tools/pancake/box_chains/tune-hipblaslt-table.sh), or set STRATA_HIPBLASLT_TABLE_NEAREST=1 "
             "(older table of this card, solution ids may name other kernels), or STRATA_HIPBLASLT_HEURISTIC=1, "
             "or STRATA_HIPBLASLT_TABLE_STRICT=1 to refuse to start without a table.";
    return m;
}

inline TablePlan plan_table(const std::vector<std::string>& names, const std::string& arch, int version,
                            const Switches& sw) {
    TablePlan p;
    int best_older = -1;
    for (const auto& n : names) {
        TableName tn;
        if (!parse_table_name(n, tn)) continue;
        p.found_keys.push_back(table_key(tn.arch, tn.version));
        if (tn.arch != arch) continue;
        if (tn.version == version) {
            p.match = TableMatch::Exact;
            p.file = n;
            p.version = version;
        } else {
            p.same_arch_other_version = true;
            if (tn.version < version && tn.version > best_older) best_older = tn.version;
        }
    }
    std::sort(p.found_keys.begin(), p.found_keys.end());
    if (p.match == TableMatch::Exact) return p;
    if (sw.nearest && best_older > 0) {
        p.match = TableMatch::Nearest;
        p.version = best_older;
        p.file = arch + "-hipblaslt-" + std::to_string(best_older) + ".txt";
        p.message = "WARNING: no hipBLASLt tuning table for key " + table_key(arch, version) + "; keys found: " +
                    join_keys(p.found_keys) + ". STRATA_HIPBLASLT_TABLE_NEAREST=1 uses " + table_key(arch, best_older) +
                    ": its solution ids belong to hipBLASLt " + std::to_string(best_older) + ", not " +
                    std::to_string(version) + ", so a row may name a different kernel than the one tuned (a slower one, or one "
                    "the per-solution gate rejects and plain hipBLASEx runs) and the last bits of a result can differ from the "
                    "tuned table's. Tune a table for this key to remove the risk.";
        return p;
    }
    p.match = TableMatch::Missing;
    p.message = no_table_message(arch, version, p.found_keys, sw,
                                 sw.nearest ? "STRATA_HIPBLASLT_TABLE_NEAREST=1 found no older table of " + arch : "",
                                 p.same_arch_other_version);
    return p;
}

// ---------------------------------------------------------------------------------------------------------------- T3: heuristic

struct HeuristicShape {
    InputType type = InputType::bf16;
    int t = 0, n = 0, k = 0, ldy = 0;
    float beta = 0.0f;
};

struct HeuristicCandidate {
    bool ok = false;               // the library's per-result status was success
    int solution_id = -1;
    uint64_t workspace_bytes = 0;
};

// The library behind the selection.  gemm.cu implements it with hipblasLtMatmulAlgoGetHeuristic (and keeps the returned algorithms
// by index); the host test fakes it.
class HeuristicBackend {
public:
    virtual ~HeuristicBackend() = default;
    // At most `requested` candidates, best first.  False (and `err`) when the library call itself failed.
    virtual bool query(const HeuristicShape& shape, int requested, std::vector<HeuristicCandidate>& out, std::string& err) = 0;
};

struct HeuristicPick {
    int index = -1;                // into the vector the backend returned; -1 = none, the caller falls back to hipBLASEx
    HeuristicCandidate candidate;
    int returned = 0;
    std::string why;               // set when index < 0
};

// The first returned candidate that succeeded and fits `workspace_limit` bytes.  With requested = 1 that is the top choice or nothing.
inline HeuristicPick pick_heuristic(HeuristicBackend& backend, const HeuristicShape& shape, int requested,
                                    uint64_t workspace_limit) {
    HeuristicPick pick;
    requested = std::max(1, std::min(requested, Switches::kMaxHeuristicCount));
    std::vector<HeuristicCandidate> got;
    std::string err;
    if (!backend.query(shape, requested, got, err)) {
        pick.why = "heuristic query failed" + (err.empty() ? std::string() : ": " + err);
        return pick;
    }
    pick.returned = (int) got.size();
    if (got.empty()) {
        pick.why = "the heuristic returned no algorithm";
        return pick;
    }
    const int look = std::min<int>((int) got.size(), requested);
    for (int i = 0; i < look; ++i) {
        if (!got[(size_t) i].ok) continue;
        if (got[(size_t) i].workspace_bytes > workspace_limit) continue;
        pick.index = i;
        pick.candidate = got[(size_t) i];
        return pick;
    }
    pick.why = "none of the " + std::to_string(look) + " returned algorithm(s) is supported within " +
               std::to_string(workspace_limit) + " workspace bytes";
    return pick;
}

// ---------------------------------------------------------------------------------------------------------------- T4: warm-up

struct WarmShape {
    InputType type = InputType::bf16;
    int n = 0, k = 0, ldy = 0, t = 0;

    bool operator<(const WarmShape& o) const {
        return std::tie(type, n, k, ldy, t) < std::tie(o.type, o.n, o.k, o.ldy, o.t);
    }
    // One device buffer holds a call: W[n,k] and X[t,k] in 16 bit, Y[ldy,t] in f32, each part on a 256-byte boundary.
    static uint64_t up256(uint64_t v) { return (v + 255ull) & ~255ull; }
    uint64_t x_offset() const { return up256(2ull * (uint64_t) n * (uint64_t) k); }
    uint64_t y_offset() const { return x_offset() + up256(2ull * (uint64_t) t * (uint64_t) k); }
    uint64_t bytes() const { return y_offset() + up256(4ull * (uint64_t) ldy * (uint64_t) t); }
};

struct WarmPlan {
    std::vector<WarmShape> shapes;     // unique, sorted
    std::vector<WarmShape> skipped;    // over the byte cap
    uint64_t buffer_bytes = 0;         // the largest of `shapes`: one allocation serves them all
};

inline WarmPlan warm_plan(const std::vector<TuningRow>& rows, uint64_t max_bytes) {
    std::set<WarmShape> unique;
    for (const auto& r : rows) {
        WarmShape s;
        s.type = r.type;
        s.n = r.n;
        s.k = r.k;
        s.ldy = r.ldy;
        s.t = r.t_bucket;
        unique.insert(s);
    }
    WarmPlan plan;
    for (const auto& s : unique) {
        if (s.bytes() > max_bytes) {
            plan.skipped.push_back(s);
            continue;
        }
        plan.shapes.push_back(s);
        plan.buffer_bytes = std::max(plan.buffer_bytes, s.bytes());
    }
    return plan;
}

class WarmBackend {
public:
    virtual ~WarmBackend() = default;
    // Run one GEMM of this shape through the engine's own call path and wait for it.  False when it did not run on hipBLASLt.
    virtual bool run(const WarmShape& shape) = 0;
};

struct WarmSummary {
    int ran = 0;
    int failed = 0;
    int skipped = 0;
    double seconds = 0.0;
    double slowest_seconds = 0.0;
    WarmShape slowest;
};

// `now` returns seconds (a steady clock in the engine, a counter in the test).
inline WarmSummary run_warmup(const WarmPlan& plan, WarmBackend& backend, const std::function<double()>& now) {
    WarmSummary s;
    s.skipped = (int) plan.skipped.size();
    const double t0 = now();
    for (const auto& shape : plan.shapes) {
        const double a = now();
        const bool ok = backend.run(shape);
        const double d = now() - a;
        (ok ? s.ran : s.failed) += 1;
        if (d > s.slowest_seconds) {
            s.slowest_seconds = d;
            s.slowest = shape;
        }
    }
    s.seconds = now() - t0;
    return s;
}

// ---------------------------------------------------------------------------------------------------------------- T3: table health

// What happened to one table row when the engine resolved it (the lookup a prompt GEMM would do).
enum class RowOutcome { Applied, MissingIndex, KernelMismatch, Unsupported, Workspace };

inline const char* outcome_name(RowOutcome o) {
    switch (o) {
        case RowOutcome::Applied: return "applied";
        case RowOutcome::MissingIndex: return "missing_index";
        case RowOutcome::KernelMismatch: return "kernel_mismatch";
        case RowOutcome::Unsupported: return "unsupported";
        case RowOutcome::Workspace: return "workspace";
    }
    return "unsupported";
}

struct RowVerdict {
    RowOutcome outcome = RowOutcome::Unsupported;
    uint64_t workspace_bytes = 0;   // what the chosen solution needs (only read when outcome == Applied)
};

// The library behind the report.  gemm.cu implements it with resolve_hipblaslt_algo; the host test fakes it.
class RowResolver {
public:
    virtual ~RowResolver() = default;
    virtual RowVerdict resolve(const TuningRow& row) = 0;
};

struct RejectedRow {
    TuningRow row;
    RowOutcome outcome = RowOutcome::Unsupported;
};

struct TableReport {
    size_t rows = 0;
    size_t applied = 0;
    size_t missing_index = 0, kernel_mismatch = 0, unsupported = 0, workspace = 0;
    std::vector<RejectedRow> rejected_first;   // the first kMaxRejectedListed rejected rows, table order
    static constexpr size_t kMaxRejectedListed = 8;
    size_t rejected() const { return missing_index + kernel_mismatch + unsupported + workspace; }
};

// Resolve every row once.  An applied row whose solution needs more than `workspace_limit` bytes is rejected as `workspace` (the
// launch would fall back to hipBLASEx, as try_hipblaslt does).
inline TableReport build_report(const std::vector<TuningRow>& rows, RowResolver& resolver, uint64_t workspace_limit) {
    TableReport rep;
    rep.rows = rows.size();
    for (const auto& r : rows) {
        RowVerdict v = resolver.resolve(r);
        if (v.outcome == RowOutcome::Applied && v.workspace_bytes > workspace_limit) v.outcome = RowOutcome::Workspace;
        switch (v.outcome) {
            case RowOutcome::Applied: ++rep.applied; continue;
            case RowOutcome::MissingIndex: ++rep.missing_index; break;
            case RowOutcome::KernelMismatch: ++rep.kernel_mismatch; break;
            case RowOutcome::Unsupported: ++rep.unsupported; break;
            case RowOutcome::Workspace: ++rep.workspace; break;
        }
        if (rep.rejected_first.size() < TableReport::kMaxRejectedListed) rep.rejected_first.push_back({r, v.outcome});
    }
    return rep;
}

inline const char* dtype_name(InputType t) { return t == InputType::bf16 ? "bf16" : "f16"; }

// "<prefix>hipBLASLt table: file=<name> version=<v> rows=<N> applied=<A> rejected=<R> (missing_index=a kernel_mismatch=b
// unsupported=c workspace=d) coverage=<c>" -- the line the proof pattern of the bench specs looks for.  `coverage` is "pending" at start and
// "<shapes served by hipBLASLt>/<shapes seen>" in the exit summary.
inline std::string report_line(const std::string& file, int version, const TableReport& r, const std::string& coverage) {
    return "hipBLASLt table: file=" + file + " version=" + std::to_string(version) + " rows=" + std::to_string(r.rows) +
           " applied=" + std::to_string(r.applied) + " rejected=" + std::to_string(r.rejected()) +
           " (missing_index=" + std::to_string(r.missing_index) + " kernel_mismatch=" + std::to_string(r.kernel_mismatch) +
           " unsupported=" + std::to_string(r.unsupported) + " workspace=" + std::to_string(r.workspace) + ") coverage=" + coverage;
}

// "row bf16 N=.. K=.. ldy=.. T=.. solution=..: <reason>" for the rejected rows kept in the report.
inline std::string rejected_rows_text(const TableReport& r) {
    std::string s;
    for (const auto& x : r.rejected_first) {
        if (!s.empty()) s += "; ";
        s += std::string(dtype_name(x.row.type)) + " N=" + std::to_string(x.row.n) + " K=" + std::to_string(x.row.k) +
             " ldy=" + std::to_string(x.row.ldy) + " T=" + std::to_string(x.row.t_bucket) + " solution=" +
             std::to_string(x.row.solution_id) + ": " + outcome_name(x.outcome);
    }
    if (r.rejected() > r.rejected_first.size())
        s += "; ... " + std::to_string(r.rejected() - r.rejected_first.size()) + " more";
    return s;
}

struct StrictVerdict {
    bool stop = false;
    std::string message;   // why (empty when stop is false)
};

// STRATA_HIPBLASLT_TABLE_STRICT=2: any rejected row stops the start.  STRATA_HIPBLASLT_TABLE_MIN_APPLIED=<pct>: applied rows below
// pct percent of the table stop it.  Neither fires without a report (the caller only asks after a REPORT pass).
inline StrictVerdict decide_strict(const Switches& sw, const TableReport& r) {
    StrictVerdict v;
    if (sw.strict2 && r.rejected() > 0) {
        v.stop = true;
        v.message = "STRATA_HIPBLASLT_TABLE_STRICT=2: " + std::to_string(r.rejected()) + " of " + std::to_string(r.rows) +
                    " table rows were rejected (" + rejected_rows_text(r) + "); refusing to start.";
    } else if (sw.min_applied_pct > 0 && r.rows > 0 && r.applied * 100 < (size_t) sw.min_applied_pct * r.rows) {
        v.stop = true;
        v.message = "STRATA_HIPBLASLT_TABLE_MIN_APPLIED=" + std::to_string(sw.min_applied_pct) + ": only " + std::to_string(r.applied) +
                    " of " + std::to_string(r.rows) + " table rows were applied (" + rejected_rows_text(r) + "); refusing to start.";
    }
    return v;
}

// Census 2.0: per (dtype, N, K, ldy) the launches, who served them and the T range seen.
enum class Served { Table = 0, Heuristic = 1, Fallback = 2, Autotuned = 3 };   // Autotuned: hipBLASLt program T5 (STRATA_HIPBLASLT_AUTOTUNE)

inline const char* served_name(Served s) {
    switch (s) {
        case Served::Table: return "table";
        case Served::Heuristic: return "heuristic";
        case Served::Fallback: return "fallback";
        case Served::Autotuned: return "autotuned";
    }
    return "fallback";
}

struct CensusKey {
    InputType type = InputType::bf16;
    int n = 0, k = 0, ldy = 0;
    bool operator<(const CensusKey& o) const { return std::tie(type, n, k, ldy) < std::tie(o.type, o.n, o.k, o.ldy); }
};

struct CensusEntry {
    uint64_t launches = 0;
    uint64_t by[4] = {0, 0, 0, 0};   // indexed by Served
    int t_min = 0, t_max = 0;
};

class Census {
public:
    void record(InputType type, int n, int k, int ldy, int t, Served by) {
        CensusEntry& e = map_[CensusKey{type, n, k, ldy}];
        if (e.launches == 0) e.t_min = e.t_max = t;
        e.t_min = std::min(e.t_min, t);
        e.t_max = std::max(e.t_max, t);
        ++e.launches;
        ++e.by[(int) by];
    }
    void clear() { map_.clear(); }
    size_t shapes() const { return map_.size(); }
    // shapes with at least one launch and no launch left to hipBLASEx
    size_t shapes_served() const {
        size_t n = 0;
        for (const auto& kv : map_) n += kv.second.by[(int) Served::Fallback] == 0 ? 1 : 0;
        return n;
    }
    std::string coverage() const { return std::to_string(shapes_served()) + "/" + std::to_string(shapes()); }
    const std::map<CensusKey, CensusEntry>& entries() const { return map_; }

    // One line per shape, most launches first: "census dtype=bf16 N=.. K=.. ldy=.. launches=.. table=.. heuristic=.. fallback=.. T=min..max".
    std::vector<std::string> lines() const {
        std::vector<std::pair<CensusKey, CensusEntry>> v(map_.begin(), map_.end());
        std::stable_sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second.launches > b.second.launches; });
        std::vector<std::string> out;
        for (const auto& kv : v) {
            const CensusEntry& e = kv.second;
            out.push_back(std::string("census dtype=") + dtype_name(kv.first.type) + " N=" + std::to_string(kv.first.n) +
                          " K=" + std::to_string(kv.first.k) + " ldy=" + std::to_string(kv.first.ldy) + " launches=" +
                          std::to_string(e.launches) + " table=" + std::to_string(e.by[0]) + " heuristic=" + std::to_string(e.by[1]) +
                          " fallback=" + std::to_string(e.by[2]) + (e.by[3] ? " autotuned=" + std::to_string(e.by[3]) : std::string()) + " T=" +
                          std::to_string(e.t_min) + ".." + std::to_string(e.t_max));   // autotuned= only appears with the autotune on
        }
        return out;
    }

private:
    std::map<CensusKey, CensusEntry> map_;
};

}  // namespace strata::prefill::hipblaslt
