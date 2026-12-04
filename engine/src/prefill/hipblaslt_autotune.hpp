#pragma once
// Host-only logic of the hipBLASLt startup autotune (hipBLASLt program T5, STRATA_HIPBLASLT_AUTOTUNE, default OFF).  No HIP types in here:
// gemm.cu supplies the library behind AutotuneBackend and this file decides, so the decisions are unit-tested on a machine without ROCm
// (hipblaslt_autotune_test.cpp, with a fake library that exercises the whole loop).
//
// What it does.  At engine start (never during a request, never inside a graph capture) the shapes the tuning table does not serve are
// timed: the heuristic's top-N candidates (and the heuristic's own first answer, "heuristic#0", which is the incumbent) are checked against the
// reference algorithm (hipblasGemmEx) and timed with the tuner's `--measure amd` method (clock-ramp warm-up, rotating operand sets, a deterministic
// shuffle, the median of batch means, successive halving: hipblaslt_timing.hpp, one copy shared with tools/hip/tune_hipblaslt.cpp).  A candidate
// replaces the incumbent only when it is faster by more than a minimum margin; otherwise the heuristic result stays (the hard guard: the
// autotune can only keep or improve on the heuristic, never regress it beyond that margin).  Results live in memory and in a cache file keyed by
// arch + hipBLASLt version + both catalog fingerprints (+ the split-K flag), so a later start reads them instead of timing again and a file of
// another build is refused.
//
// Exactness class: E1 (opt-in, default off).  A timed winner can be a different solution than the table's or hipBLASEx's and may sum in another
// order: the last bit of a prompt GEMM can differ.  Every candidate passes the accuracy gate of the tuner (rel_l2 <= 1e-4, max_abs <= 1e-2, finite,
// no write into the ldy padding) against hipblasGemmEx on the same operands.  Split-K (GSU > 1) candidates are skipped unless
// STRATA_HIPBLASLT_AUTOTUNE_SPLITK=1 (they change the order of the K sum the most; lossy class, program item T8).  The quality gate decides before
// any default.
//
// Interplay (all tested here):
//   * TABLE rows win: an autotuned algorithm only replaces what the table did not serve (no row, or a row rejected / replaced by the heuristic).
//   * HEURISTIC / HEURISTIC_COUNT fill only what the autotune did not cover.
//   * STRATA_HCD_EXACT=1 pins the hyper-connection down shape (bf16 N 320, K 10240, ldy 320) to solutions 1176 / 1177 of a calibration build:
//     that shape is never planned, so the autotune cannot put another solution under it (is_hcd_pinned).
//   * T3 REPORT: autotuned rows stay "rejected" in the table report line (they are not "applied"); a separate autotune line says how many
//     rejected rows were covered.  STRICT=2 refuses to start when a rejected row is NOT covered by the autotune; STRATA_HIPBLASLT_TABLE_MIN_APPLIED
//     counts applied + covered rows (decide_strict_autotune).  With the autotune off both are decide_strict.
#include "hipblaslt_policy.hpp"
#include "hipblaslt_timing.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <system_error>
#include <tuple>
#include <vector>

namespace strata::prefill::hipblaslt {

// The tuner's accuracy gate (tune_hipblaslt.cpp REL_L2_TOL / MAX_ABS_TOL).
inline constexpr double kAutotuneRelL2Tol = 1e-4;
inline constexpr double kAutotuneMaxAbsTol = 1e-2;

// ------------------------------------------------------------------------------------------------------------------------ switches

struct AutotuneSwitches {
    bool on = false;                    // STRATA_HIPBLASLT_AUTOTUNE
    int top_n = 16;                     // STRATA_HIPBLASLT_AUTOTUNE_N, 1..kMaxTopN: the heuristic's top-N are the candidates
    double budget_s = 60.0;             // STRATA_HIPBLASLT_AUTOTUNE_BUDGET_S: wall seconds for the whole pass (1..3600)
    uint64_t max_bytes = 768ull << 20;  // STRATA_HIPBLASLT_AUTOTUNE_MAX_MIB: device bytes of scratch operands (the WARMUP cap pattern)
    std::string shapes_file;            // STRATA_HIPBLASLT_AUTOTUNE_SHAPES: lines "dtype N K ldy T"
    bool splitk = false;                // STRATA_HIPBLASLT_AUTOTUNE_SPLITK: allow GSU > 1 candidates (lossy class)
    double margin_pct = 2.0;            // STRATA_HIPBLASLT_AUTOTUNE_MARGIN_PCT, 0..50: a candidate must beat the incumbent by more than this
    std::string cache;                  // STRATA_HIPBLASLT_AUTOTUNE_CACHE: folder of the cache file; "off" / "0" = no file; "" = the default folder
    std::string note;                   // a value that was not understood (the caller prints it)

    static constexpr int kMaxTopN = 64;

    static AutotuneSwitches from_env(const EnvGetter& get) {
        AutotuneSwitches s;
        const char* on = get("STRATA_HIPBLASLT_AUTOTUNE");
        s.on = switch_on(on);
        if (on != nullptr && *on && !s.on && !switch_word_off(on))
            s.note += std::string("STRATA_HIPBLASLT_AUTOTUNE=") + on + " is not 0 or 1; the autotune stays off. ";
        if (const char* v = get("STRATA_HIPBLASLT_AUTOTUNE_N"); v != nullptr && *v) {
            char* end = nullptr;
            const long x = std::strtol(v, &end, 10);
            if (end == v || *end || x < 1 || x > kMaxTopN)
                s.note += std::string("STRATA_HIPBLASLT_AUTOTUNE_N=") + v + " is not 1.." + std::to_string(kMaxTopN) + "; using 16. ";
            else
                s.top_n = (int) x;
        }
        if (const char* v = get("STRATA_HIPBLASLT_AUTOTUNE_BUDGET_S"); v != nullptr && *v) {
            char* end = nullptr;
            const double x = std::strtod(v, &end);
            if (end == v || *end || !(x >= 1.0) || x > 3600.0)
                s.note += std::string("STRATA_HIPBLASLT_AUTOTUNE_BUDGET_S=") + v + " is not 1..3600 seconds; using 60. ";
            else
                s.budget_s = x;
        }
        if (const char* v = get("STRATA_HIPBLASLT_AUTOTUNE_MAX_MIB"); v != nullptr && *v) {
            char* end = nullptr;
            const long long x = std::strtoll(v, &end, 10);
            if (end == v || *end || x < 1 || x > (1ll << 20))
                s.note += std::string("STRATA_HIPBLASLT_AUTOTUNE_MAX_MIB=") + v + " is not a number of MiB; using 768. ";
            else
                s.max_bytes = (uint64_t) x << 20;
        }
        if (const char* v = get("STRATA_HIPBLASLT_AUTOTUNE_MARGIN_PCT"); v != nullptr && *v) {
            char* end = nullptr;
            const double x = std::strtod(v, &end);
            if (end == v || *end || !(x >= 0.0) || x > 50.0)
                s.note += std::string("STRATA_HIPBLASLT_AUTOTUNE_MARGIN_PCT=") + v + " is not 0..50; using 2. ";
            else
                s.margin_pct = x;
        }
        if (const char* v = get("STRATA_HIPBLASLT_AUTOTUNE_SHAPES"); v != nullptr && *v) s.shapes_file = v;
        if (const char* v = get("STRATA_HIPBLASLT_AUTOTUNE_CACHE"); v != nullptr && *v) s.cache = v;
        s.splitk = switch_on(get("STRATA_HIPBLASLT_AUTOTUNE_SPLITK"));
        return s;
    }

    bool cache_disabled() const { return cache == "off" || cache == "0"; }
};

// ------------------------------------------------------------------------------------------------------------------------ shapes

struct AutoShape {
    InputType type = InputType::bf16;
    int n = 0, k = 0, ldy = 0, t = 0;

    bool operator<(const AutoShape& o) const { return std::tie(type, n, k, ldy, t) < std::tie(o.type, o.n, o.k, o.ldy, o.t); }
    bool operator==(const AutoShape& o) const { return type == o.type && n == o.n && k == o.k && ldy == o.ldy && t == o.t; }
    double flops() const { return 2.0 * (double) n * (double) k * (double) t; }
    // The scratch one shape needs with a single operand set: W[n,k] and X[t,k] in 16 bit, the reference Y and the candidate Y (f32, ldy x t),
    // each part on a 256-byte boundary.  More operand sets (clock/cache rotation) are added by the caller while the cap allows.
    static uint64_t up256(uint64_t v) { return (v + 255ull) & ~255ull; }
    uint64_t set_bytes() const { return up256(2ull * (uint64_t) n * (uint64_t) k) + up256(2ull * (uint64_t) t * (uint64_t) k); }
    uint64_t out_bytes() const { return 2ull * up256(4ull * (uint64_t) ldy * (uint64_t) t); }
    uint64_t min_bytes() const { return set_bytes() + out_bytes(); }
};

inline std::string shape_text(const AutoShape& s) {
    return std::string(dtype_name(s.type)) + " N=" + std::to_string(s.n) + " K=" + std::to_string(s.k) + " ldy=" + std::to_string(s.ldy) +
           " T=" + std::to_string(s.t);
}

// STRATA_HCD_EXACT=1 (prefill.cpp reads only a leading '1'): the HC down projection is taken by a kernel that copies hipBLASLt solution
// 1176 / 1177's summation order, and only when the table makes hipBLASLt pick one of them (gemm.cu Gemm::bf16_hcd_exact asks
// hipblaslt_solution_for(bf16, T, N 320, K 10240, ldy 320)).  That shape is therefore pinned: the autotune never plans it.
inline bool is_hcd_pinned(const AutoShape& s, bool hcd_exact_on) {
    return hcd_exact_on && s.type == InputType::bf16 && s.n == 320 && s.k == 10240 && s.ldy == 320;
}

// "dtype N K ldy T" per line ('#' comments, blank lines).  A bad line is reported in `errs` and skipped.
inline std::vector<AutoShape> parse_shape_lines(const std::string& text, std::vector<std::string>& errs) {
    std::vector<AutoShape> out;
    std::istringstream in(text);
    std::string line;
    int no = 0;
    while (std::getline(in, line)) {
        ++no;
        const auto hash = line.find('#');
        if (hash != std::string::npos) line.resize(hash);
        std::istringstream cols(line);
        std::string d, extra;
        long long n = 0, k = 0, ldy = 0, t = 0;
        if (!(cols >> d)) continue;   // blank
        if (!(cols >> n >> k >> ldy >> t) || (cols >> extra) || (d != "bf16" && d != "f16") || n <= 0 || k <= 0 || t <= 0 || ldy < n ||
            n > 1000000 || k > 1000000 || ldy > 10000000 || t > 10000000) {
            errs.push_back("line " + std::to_string(no) + ": expected \"bf16|f16 N K ldy T\"");
            continue;
        }
        AutoShape s;
        s.type = d == "bf16" ? InputType::bf16 : InputType::f16;
        s.n = (int) n;
        s.k = (int) k;
        s.ldy = (int) ldy;
        s.t = (int) t;
        out.push_back(s);
    }
    return out;
}

// The built-in seed list used where no table row serves a shape: the (dtype, N, K, ldy) of the shipped gfx1100-hipblaslt-100500 table (the
// model geometry's prompt GEMMs) x T in {8192, 32768}.  No guessing from the model file in v1.
inline std::vector<AutoShape> builtin_seed_shapes() {
    struct G {
        InputType type;
        int n, k, ldy;
    };
    static const G geo[] = {
        {InputType::bf16, 1, 2560, 1},        {InputType::bf16, 4, 10240, 4},       {InputType::bf16, 48, 2560, 96},
        {InputType::bf16, 128, 2560, 128},    {InputType::bf16, 320, 10240, 320},   {InputType::bf16, 512, 2560, 512},
        {InputType::bf16, 2560, 2560, 2560},  {InputType::bf16, 10240, 320, 10240}, {InputType::bf16, 10240, 2560, 10240},
        {InputType::f16, 512, 2560, 512},     {InputType::f16, 640, 2560, 640},     {InputType::f16, 2560, 640, 2560},
        {InputType::f16, 2560, 6144, 2560},   {InputType::f16, 6144, 2560, 6144},   {InputType::f16, 10240, 2560, 10240},
        {InputType::f16, 12288, 2560, 12288},
    };
    std::vector<AutoShape> v;
    for (const G& g : geo)
        for (int t : {8192, 32768}) {
            AutoShape s;
            s.type = g.type;
            s.n = g.n;
            s.k = g.k;
            s.ldy = g.ldy;
            s.t = t;
            v.push_back(s);
        }
    return v;
}

struct AutotunePlan {
    std::vector<AutoShape> shapes;          // to time, largest FLOPs first (unknown census weight at a first start)
    std::vector<AutoShape> skipped_memory;  // over the scratch cap
    std::vector<AutoShape> pinned;          // held back by STRATA_HCD_EXACT
    size_t duplicates = 0;                  // the same shape named twice (rejected rows + seeds + file)
};

// Which shapes to time: every rejected table row's shape (its T bucket), the shapes of the SHAPES file, and the built-in seeds that NO table row
// serves (the (dtype, N, K, ldy) has no row at any T: the case of a missing / wrong-version table).  `table_has_row(type, n, k, ldy)` is the
// table's closest() lookup.  Deduplicated, pinned and over-cap shapes set aside, ordered by FLOPs descending then by the shape order.
inline AutotunePlan plan_shapes(const std::vector<AutoShape>& rejected, const std::vector<AutoShape>& seeds, const std::vector<AutoShape>& file_shapes,
                                const std::function<bool(InputType, int, int, int)>& table_has_row, bool hcd_exact_on, uint64_t max_bytes) {
    AutotunePlan plan;
    std::set<AutoShape> seen;
    std::vector<AutoShape> wanted;
    const auto add = [&](const AutoShape& s) {
        if (!seen.insert(s).second) {
            ++plan.duplicates;
            return;
        }
        wanted.push_back(s);
    };
    for (const auto& s : rejected) add(s);
    for (const auto& s : file_shapes) add(s);
    for (const auto& s : seeds)
        if (!table_has_row || !table_has_row(s.type, s.n, s.k, s.ldy)) add(s);
    for (const auto& s : wanted) {
        if (is_hcd_pinned(s, hcd_exact_on)) {
            plan.pinned.push_back(s);
            continue;
        }
        if (s.min_bytes() > max_bytes) {
            plan.skipped_memory.push_back(s);
            continue;
        }
        plan.shapes.push_back(s);
    }
    std::stable_sort(plan.shapes.begin(), plan.shapes.end(), [](const AutoShape& a, const AutoShape& b) {
        if (a.flops() != b.flops()) return a.flops() > b.flops();
        return a < b;
    });
    return plan;
}

// ------------------------------------------------------------------------------------------------------------------------ candidates

// The GSU value of a solution name ("...GSU2..."), -1 when the name carries none.  "GSUC", "GSUWGMRR" and the like are other tokens.
inline int solution_gsu(const std::string& name) {
    size_t pos = 0;
    while ((pos = name.find("GSU", pos)) != std::string::npos) {
        const size_t d = pos + 3;
        size_t e = d;
        while (e < name.size() && name[e] >= '0' && name[e] <= '9') ++e;
        if (e > d && e - d <= 6) return std::atoi(name.substr(d, e - d).c_str());
        pos = d;
    }
    return -1;
}

struct AutoCand {
    int heur_index = -1;        // position in the library's heuristic list
    int solution_id = -1;
    uint64_t sol_hash = 0;
    uint64_t kern_hash = 0;
    uint64_t workspace = 0;
    std::string name;           // solution name, for the log line
};

struct RawCand {
    AutoCand c;
    bool state_ok = false;      // the library's per-result status was success
    bool supported = false;     // matmulIsAlgoSupported at this shape
};

struct CandFilterStats {
    int dropped_state = 0, dropped_unsupported = 0, dropped_workspace = 0, dropped_splitk = 0, dropped_duplicate = 0;
};

// The heuristic list -> candidates: library status ok, supported, workspace <= the engine's, not split-K unless allowed, one entry per
// solution.  Order is kept, so index 0 stays the heuristic's own first answer when it survives.
inline std::vector<AutoCand> filter_candidates(const std::vector<RawCand>& raw, uint64_t workspace_limit, bool splitk_ok, CandFilterStats* stats = nullptr) {
    CandFilterStats local;
    CandFilterStats& st = stats ? *stats : local;
    std::vector<AutoCand> out;
    std::set<int> ids;
    for (const auto& r : raw) {
        if (!r.state_ok) {
            ++st.dropped_state;
            continue;
        }
        if (!r.supported) {
            ++st.dropped_unsupported;
            continue;
        }
        if (!tune_logic::within_cap((size_t) r.c.workspace, (size_t) workspace_limit)) {
            ++st.dropped_workspace;
            continue;
        }
        if (!splitk_ok && solution_gsu(r.c.name) > 1) {
            ++st.dropped_splitk;
            continue;
        }
        if (!ids.insert(r.c.solution_id).second) {
            ++st.dropped_duplicate;
            continue;
        }
        out.push_back(r.c);
    }
    return out;
}

struct AutoErr {
    bool launched = false;       // the candidate ran
    bool finite = true;
    double rel_l2 = 0.0, max_abs = 0.0;
    size_t padding_writes = 0;
};

inline bool accuracy_ok(const AutoErr& e) {
    return e.launched && e.finite && e.padding_writes == 0 && e.rel_l2 <= kAutotuneRelL2Tol && e.max_abs <= kAutotuneMaxAbsTol;
}

// Batch length: enough calls that a batch lasts about `target_ms`, from a per-call estimate.
inline int choose_iters(double est_ms, double target_ms, int min_iters, int max_iters) {
    if (!(est_ms > 0.0)) return std::max(1, min_iters);
    const double want = target_ms / est_ms;
    const long n = (long) (want + 0.999999);
    return (int) std::max<long>(std::max(1, min_iters), std::min<long>(n, std::max(1, max_iters)));
}

// ------------------------------------------------------------------------------------------------------------------------ the loop

// The library behind the loop.  gemm.cu implements it with hipBLASLt (+ hipblasGemmEx as the reference) on the engine's own handle and stream; the host
// test fakes it.  Entry -1 of batch() is the reference algorithm.
class AutotuneBackend {
public:
    virtual ~AutotuneBackend() = default;
    // The filtered candidates of the shape, the heuristic's own order (filter_candidates).  False (and `err`) when the library call failed.
    virtual bool candidates(const AutoShape& shape, int top_n, std::vector<AutoCand>& out, std::string& err) = 0;
    // Make the operands and the reference result of the shape.  False (and `why`) when it cannot (memory).
    virtual bool begin(const AutoShape& shape, std::string& why) = 0;
    // Run candidate `i` once on the operands and compare with the reference result.
    virtual AutoErr check(size_t i) = 0;
    // Clock-ramp warm-up: run the heaviest loop (the reference) for `seconds`.
    virtual void ramp(double seconds) = 0;
    // `iters` calls of entry (-1 = reference, else candidate index) over the rotating operand sets, ms per call; < 0 when a call was refused.
    virtual double batch(int entry, int iters) = 0;
    virtual void end() = 0;
};

enum class AutoOutcome { Tuned, KeptHeuristic, Cached, NoCandidates, AllFailed, NoWin, BudgetCut, Skipped };

inline const char* autotune_outcome_name(AutoOutcome o) {
    switch (o) {
        case AutoOutcome::Tuned: return "tuned";
        case AutoOutcome::KeptHeuristic: return "kept_heuristic";
        case AutoOutcome::Cached: return "cached";
        case AutoOutcome::NoCandidates: return "no_candidates";
        case AutoOutcome::AllFailed: return "all_failed";
        case AutoOutcome::NoWin: return "no_win";
        case AutoOutcome::BudgetCut: return "budget_cut";
        case AutoOutcome::Skipped: return "skipped";
    }
    return "skipped";
}

// An outcome that leaves the shape on an algorithm the autotune measured (or read from its own cache): the shape is "covered".
inline bool autotune_covers(AutoOutcome o) { return o == AutoOutcome::Tuned || o == AutoOutcome::KeptHeuristic || o == AutoOutcome::Cached; }

struct AutoResult {
    AutoShape shape;
    AutoOutcome outcome = AutoOutcome::Skipped;
    int cand = -1;                 // index into the backend's candidate list of the algorithm to use (-1 when not covered / Cached)
    AutoCand chosen;
    double ms = 0.0;               // chosen
    double ms_heur = 0.0;          // incumbent (heuristic#0 or the first usable)
    double ms_blas = 0.0;          // reference algorithm
    double rel_l2 = 0.0;
    int incumbent = -1;
    bool heuristic0_usable = false;
    int checked = 0, accuracy_rejected = 0, timed = 0;
    std::string note;
};

struct AutotuneConfig {
    int top_n = 16;
    double budget_s = 60.0;
    double margin_pct = 2.0;
    int halve_keep = 8;
    int reps = 3;
    double target_batch_ms = 25.0;
    int min_iters = 3, max_iters = 20;
    double warm_first_s = 4.0, warm_s = 0.75;
    uint64_t seed = 12345;
};

struct AutotuneSummary {
    int planned = 0, tuned = 0, kept = 0, cached = 0, no_result = 0, budget_cut = 0;
    size_t skipped_memory = 0, pinned = 0;
    size_t rejected_rows = 0, covered_rows = 0;   // table rows rejected at start / of those, covered by an autotune result
    double seconds = 0.0, budget_s = 0.0;
    bool cache_read = false, cache_written = false;
};

inline void tally(AutotuneSummary& s, const AutoResult& r) {
    switch (r.outcome) {
        case AutoOutcome::Tuned: ++s.tuned; break;
        case AutoOutcome::KeptHeuristic: ++s.kept; break;
        case AutoOutcome::Cached: ++s.cached; break;
        case AutoOutcome::BudgetCut: ++s.budget_cut; break;
        default: ++s.no_result; break;
    }
}

namespace detail {
inline double rep_median(const std::vector<double>& v) { return tune_logic::median(v); }
}  // namespace detail

// One shape.  `deadline` is an absolute `now()` time: no new work starts after it; a shape cut before a full set of timings exists is discarded
// (BudgetCut): a partial measurement never replaces the incumbent.  `first` = the first shape of the process (a longer clock ramp).
inline AutoResult autotune_shape(const AutoShape& shape, AutotuneBackend& be, const AutotuneConfig& cfg, const std::function<double()>& now,
                                 double deadline, bool first, int shape_no) {
    AutoResult res;
    res.shape = shape;
    std::vector<AutoCand> cands;
    std::string err;
    if (!be.candidates(shape, cfg.top_n, cands, err)) {
        res.outcome = AutoOutcome::NoCandidates;
        res.note = "heuristic query failed" + (err.empty() ? std::string() : ": " + err);
        return res;
    }
    if (cands.empty()) {
        res.outcome = AutoOutcome::NoCandidates;
        res.note = "no usable heuristic candidate";
        return res;
    }
    std::string why;
    if (!be.begin(shape, why)) {
        res.outcome = AutoOutcome::Skipped;
        res.note = why;
        return res;
    }
    struct Guard {
        AutotuneBackend& b;
        ~Guard() { b.end(); }
    } guard{be};

    // accuracy gate: candidate 0 (heuristic#0) first, so the incumbent is settled before any budget cut can stop the loop
    std::vector<bool> ok(cands.size(), false);
    std::vector<double> rel(cands.size(), 0.0);
    for (size_t i = 0; i < cands.size(); ++i) {
        if (i > 0 && now() >= deadline) break;
        const AutoErr e = be.check(i);
        ++res.checked;
        if (accuracy_ok(e)) {
            ok[i] = true;
            rel[i] = e.rel_l2;
        } else {
            ++res.accuracy_rejected;
        }
    }
    std::vector<size_t> alive;
    for (size_t i = 0; i < cands.size(); ++i)
        if (ok[i]) alive.push_back(i);
    res.heuristic0_usable = ok[0];
    if (alive.empty()) {
        res.outcome = AutoOutcome::AllFailed;
        res.note = "no candidate passed the accuracy gate";
        return res;
    }
    // the incumbent: heuristic#0, else the first candidate that passed (the heuristic's own order)
    const int incumbent = (int) alive.front();
    res.incumbent = incumbent;

    if (now() >= deadline) {
        res.outcome = AutoOutcome::BudgetCut;
        res.note = "budget used up before the timing";
        return res;
    }
    be.ramp(first ? cfg.warm_first_s : cfg.warm_s);

    // the reference gives the per-call estimate (batch length) and the "vs blas" column
    const double est = be.batch(-1, 3);
    const int iters = choose_iters(est, cfg.target_batch_ms, cfg.min_iters, cfg.max_iters);

    // pass 1: successive halving when there are more than halve_keep candidates; the incumbent always stays
    if ((int) alive.size() > cfg.halve_keep) {
        std::vector<double> p1;
        for (size_t i : alive) {
            if (now() >= deadline && (int) i != incumbent) {
                p1.push_back(std::numeric_limits<double>::infinity());
                continue;
            }
            (void) be.batch((int) i, 1);
            const double ms = be.batch((int) i, 3);
            p1.push_back(ms < 0 ? std::numeric_limits<double>::infinity() : ms);
        }
        const auto keep = tune_logic::halving_select(p1, (size_t) cfg.halve_keep);
        std::vector<size_t> next;
        for (size_t j = 0; j < alive.size(); ++j) {
            const bool kept = std::find(keep.begin(), keep.end(), j) != keep.end();
            if ((kept && p1[j] != std::numeric_limits<double>::infinity()) || (int) alive[j] == incumbent) next.push_back(alive[j]);
        }
        alive = next;
    }

    // pass 2: the reference + the survivors, shuffled per rep, the median of the batch means; rep 0 always completes, further reps while the budget lasts
    std::vector<int> ents{-1};
    for (size_t i : alive) ents.push_back((int) i);
    std::vector<std::vector<double>> times(ents.size());
    std::vector<bool> failed(ents.size(), false);
    int reps_done = 0;
    for (int rep = 0; rep < std::max(1, cfg.reps); ++rep) {
        if (rep > 0 && now() >= deadline) break;
        const auto order = tune_logic::shuffled_order(ents.size(), cfg.seed ^ (0x9E3779B97F4A7C15ULL * (uint64_t) (shape_no + 1)), rep);
        for (size_t e : order) {
            if (failed[e]) continue;
            (void) be.batch(ents[e], 2);
            const double ms = be.batch(ents[e], iters);
            if (ms < 0) failed[e] = true;
            else times[e].push_back(ms);
        }
        ++reps_done;
    }
    res.timed = 0;
    std::vector<double> ms_of(cands.size(), 0.0);
    std::vector<bool> usable(cands.size(), false);
    for (size_t e = 1; e < ents.size(); ++e) {
        const size_t ci = (size_t) ents[e];
        if (failed[e] || times[e].empty()) continue;
        ms_of[ci] = detail::rep_median(times[e]);
        usable[ci] = true;
        ++res.timed;
    }
    res.ms_blas = (!failed[0] && !times[0].empty()) ? detail::rep_median(times[0]) : 0.0;
    if (res.timed == 0) {
        res.outcome = reps_done == 0 ? AutoOutcome::BudgetCut : AutoOutcome::AllFailed;
        res.note = "no candidate could be timed";
        return res;
    }

    // the decision: fastest usable candidate (ties: the lower index); it replaces the incumbent only by more than the margin
    int win = -1;
    for (size_t i = 0; i < cands.size(); ++i)
        if (usable[i] && (win < 0 || ms_of[i] < ms_of[(size_t) win])) win = (int) i;
    const bool inc_usable = usable[(size_t) incumbent];
    if (inc_usable) res.ms_heur = ms_of[(size_t) incumbent];
    const auto take = [&](int idx, AutoOutcome o) {
        res.outcome = o;
        res.cand = idx;
        res.chosen = cands[(size_t) idx];
        res.ms = ms_of[(size_t) idx];
        res.rel_l2 = rel[(size_t) idx];
    };
    if (inc_usable) {
        if (win != incumbent && ms_of[(size_t) win] < ms_of[(size_t) incumbent] &&
            !tune_logic::keeps_incumbent(ms_of[(size_t) incumbent], ms_of[(size_t) win], cfg.margin_pct)) {
            take(win, AutoOutcome::Tuned);
        } else {
            take(incumbent, AutoOutcome::KeptHeuristic);
            if (win != incumbent) res.note = "best candidate within the " + std::to_string(cfg.margin_pct) + "% margin: the heuristic result stays";
        }
        return res;
    }
    // the incumbent did not time (a refused call): the floor is the reference algorithm; a winner must beat it by the margin, else nothing changes
    if (res.ms_blas > 0.0 && ms_of[(size_t) win] < res.ms_blas &&
        !tune_logic::keeps_incumbent(res.ms_blas, ms_of[(size_t) win], cfg.margin_pct)) {
        take(win, AutoOutcome::Tuned);
        res.note = "the heuristic result did not run: beat the reference algorithm instead";
    } else {
        res.outcome = AutoOutcome::NoWin;
        res.note = "the heuristic result did not run and no candidate beat the reference by the margin";
    }
    return res;
}

struct AutotuneRun {
    std::vector<AutoResult> results;
    AutotuneSummary summary;
};

// All shapes in plan order until the budget is used up; the rest is reported as BudgetCut.  `on_result` sees every result while the backend still
// holds the candidate list (the engine installs the algorithm there).
inline AutotuneRun run_autotune(const std::vector<AutoShape>& shapes, AutotuneBackend& be, const AutotuneConfig& cfg, const std::function<double()>& now,
                                const std::function<void(const AutoResult&)>& on_result = {}) {
    AutotuneRun run;
    run.summary.planned = (int) shapes.size();
    run.summary.budget_s = cfg.budget_s;
    const double t0 = now();
    const double deadline = t0 + cfg.budget_s;
    bool first = true;
    int no = 0;
    for (const auto& s : shapes) {
        AutoResult r;
        if (now() >= deadline) {
            r.shape = s;
            r.outcome = AutoOutcome::BudgetCut;
            r.note = "budget used up before this shape";
        } else {
            r = autotune_shape(s, be, cfg, now, deadline, first, no);
            first = false;
        }
        ++no;
        tally(run.summary, r);
        if (on_result) on_result(r);
        run.results.push_back(r);
    }
    run.summary.seconds = now() - t0;
    return run;
}

// ------------------------------------------------------------------------------------------------------------------------ lines

inline std::string autotune_decision_line(const AutoResult& r, const char* tag) {
    char buf[96];
    std::string s = "STRATA_HIPBLASLT_AUTOTUNE: " + shape_text(r.shape) + " -> ";
    if (!autotune_covers(r.outcome)) return s + "not covered (" + autotune_outcome_name(r.outcome) + (r.note.empty() ? "" : ": " + r.note) + ")";
    s += "solution " + std::to_string(r.chosen.solution_id) + " (" + tag + ")";
    std::snprintf(buf, sizeof buf, " %.4f ms vs heuristic#0 %.4f ms vs blas %.4f ms", r.ms, r.ms_heur, r.ms_blas);
    return s + buf;
}

inline std::string autotune_summary_line(const AutotuneSummary& s) {
    char sec[64];
    std::snprintf(sec, sizeof sec, "%.2f budget_s=%.0f", s.seconds, s.budget_s);
    return "STRATA_HIPBLASLT_AUTOTUNE: shapes planned=" + std::to_string(s.planned) + " tuned=" + std::to_string(s.tuned) +
           " kept_heuristic=" + std::to_string(s.kept) + " cached=" + std::to_string(s.cached) + " no_result=" + std::to_string(s.no_result) +
           " budget_cut=" + std::to_string(s.budget_cut) + " skipped_memory=" + std::to_string(s.skipped_memory) + " pinned_hcd_exact=" +
           std::to_string(s.pinned) + " rejected_rows=" + std::to_string(s.rejected_rows) + " covered_rows=" + std::to_string(s.covered_rows) +
           " cache_read=" + (s.cache_read ? "1" : "0") + " cache_written=" + (s.cache_written ? "1" : "0") + " seconds=" + sec;
}

// ------------------------------------------------------------------------------------------------------------------------ T3 interplay

// How many rejected table rows an autotune result covers: the row's shape (dtype, N, K, ldy, T bucket) has a covering outcome.
inline size_t count_covered_rows(const std::vector<AutoShape>& rejected_rows, const std::vector<AutoResult>& results) {
    std::set<AutoShape> covered;
    for (const auto& r : results)
        if (autotune_covers(r.outcome)) covered.insert(r.shape);
    size_t n = 0;
    for (const auto& s : rejected_rows) n += covered.count(s) ? 1 : 0;
    return n;
}

// STRATA_HIPBLASLT_TABLE_STRICT=2 and STRATA_HIPBLASLT_TABLE_MIN_APPLIED after the autotune.  A rejected row the autotune covers counts as
// served: STRICT=2 stops only when a rejected row is still uncovered, MIN_APPLIED counts applied + covered rows.  covered == 0 is decide_strict.
inline StrictVerdict decide_strict_autotune(const Switches& sw, const TableReport& r, size_t covered) {
    covered = std::min(covered, r.rejected());
    if (covered == 0) return decide_strict(sw, r);
    StrictVerdict v;
    const size_t left = r.rejected() - covered;
    if (sw.strict2 && left > 0) {
        v.stop = true;
        v.message = "STRATA_HIPBLASLT_TABLE_STRICT=2: " + std::to_string(left) + " of " + std::to_string(r.rows) +
                    " table rows are still rejected after STRATA_HIPBLASLT_AUTOTUNE covered " + std::to_string(covered) + " (" +
                    rejected_rows_text(r) + "); refusing to start.";
    } else if (sw.min_applied_pct > 0 && r.rows > 0 && (r.applied + covered) * 100 < (size_t) sw.min_applied_pct * r.rows) {
        v.stop = true;
        v.message = "STRATA_HIPBLASLT_TABLE_MIN_APPLIED=" + std::to_string(sw.min_applied_pct) + ": only " + std::to_string(r.applied) + " applied + " +
                    std::to_string(covered) + " autotuned of " + std::to_string(r.rows) + " table rows (" + rejected_rows_text(r) + "); refusing to start.";
    }
    return v;
}

// ------------------------------------------------------------------------------------------------------------------------ lookup

// Autotuned algorithms by shape, found the way TuningTable::closest finds a row: same (dtype, N, K, ldy), the nearest T bucket (the lower one on a tie).
template <class V>
class AutoLookup {
public:
    void put(const AutoShape& s, const V& v) { map_[s] = v; }
    bool empty() const { return map_.empty(); }
    size_t size() const { return map_.size(); }
    const V* closest(InputType type, int n, int k, int ldy, int t) const {
        const V* best = nullptr;
        int64_t best_d = std::numeric_limits<int64_t>::max();
        int best_t = 0;
        for (const auto& kv : map_) {
            const AutoShape& s = kv.first;
            if (s.type != type || s.n != n || s.k != k || s.ldy != ldy) continue;
            const int64_t d = s.t >= t ? int64_t(s.t) - t : int64_t(t) - s.t;
            if (d < best_d || (d == best_d && s.t < best_t)) {
                best = &kv.second;
                best_d = d;
                best_t = s.t;
            }
        }
        return best;
    }

private:
    std::map<AutoShape, V> map_;
};

// ------------------------------------------------------------------------------------------------------------------------ cache file

struct CacheKey {
    std::string arch;
    int version = 0;
    uint64_t cat_bf16 = 0, cat_f16 = 0;
    bool splitk = false;
};

inline uint64_t combined_catalog_hash(uint64_t cat_bf16, uint64_t cat_f16) { return fnv1a64(hash16(cat_bf16) + hash16(cat_f16)); }

// <folder>/hipblaslt-autotune-<arch>-<version>-<combined catalog hash>[-sk].txt.  Never of the form <arch>-hipblaslt-<version>.txt (the shipped
// tables), so it cannot collide with or replace one.
inline std::string autotune_cache_file_name(const CacheKey& k) {
    return "hipblaslt-autotune-" + k.arch + "-" + std::to_string(k.version) + "-" + hash16(combined_catalog_hash(k.cat_bf16, k.cat_f16)) +
           (k.splitk ? "-sk" : "") + ".txt";
}

// The folder of the cache file: STRATA_HIPBLASLT_AUTOTUNE_CACHE, else $XDG_CACHE_HOME/strata, else $HOME/.cache/strata, else %LOCALAPPDATA%\strata.
// "" = no file cache (switched off, or no folder known).
inline std::string autotune_cache_dir(const AutotuneSwitches& sw, const EnvGetter& get) {
    if (sw.cache_disabled()) return "";
    if (!sw.cache.empty()) return sw.cache;
    const auto nonempty = [&](const char* n) -> const char* {
        const char* v = get(n);
        return v != nullptr && *v ? v : nullptr;
    };
    if (const char* x = nonempty("XDG_CACHE_HOME")) return std::string(x) + "/strata";
    if (const char* h = nonempty("HOME")) return std::string(h) + "/.cache/strata";
    if (const char* l = nonempty("LOCALAPPDATA")) return std::string(l) + "/strata";
    return "";
}

struct CacheRow {
    AutoShape shape;
    int solution_id = -1;
    uint64_t ws_bytes = 0;
    uint64_t sol_hash = 0, kern_hash = 0;
    bool kept = false;           // the heuristic result stayed (outcome kept_heuristic)
    double ms = 0, ms_heur = 0, ms_blas = 0;
};

// The cache text: a V3 tuning table (so STRATA_HIPBLASLT_TUNING can load it as one) plus comment lines the autotune reads back.
inline std::string format_cache(const CacheKey& key, const AutotuneConfig& cfg, const std::vector<CacheRow>& rows) {
    std::string s = "STRATA_HIPBLASLT_TUNING_V3 " + key.arch + " " + std::to_string(key.version) + " cat_bf16=" + hash16(key.cat_bf16) +
                    " cat_f16=" + hash16(key.cat_f16) + "\n";
    char buf[160];
    std::snprintf(buf, sizeof buf, "# autotune-cache v1 splitk=%d n=%d margin_pct=%.3f\n", key.splitk ? 1 : 0, cfg.top_n, cfg.margin_pct);
    s += buf;
    s += "# written by the startup autotune (STRATA_HIPBLASLT_AUTOTUNE); loaded by it on a later start, or as a V3 table by STRATA_HIPBLASLT_TUNING\n";
    std::vector<CacheRow> sorted = rows;
    std::sort(sorted.begin(), sorted.end(), [](const CacheRow& a, const CacheRow& b) { return a.shape < b.shape; });
    for (const auto& r : sorted) {
        std::snprintf(buf, sizeof buf, "  # autotune outcome=%s ms=%.5f heur_ms=%.5f blas_ms=%.5f", r.kept ? "kept" : "tuned", r.ms, r.ms_heur, r.ms_blas);
        s += std::string(dtype_name(r.shape.type)) + " " + std::to_string(r.shape.n) + " " + std::to_string(r.shape.k) + " " + std::to_string(r.shape.ldy) +
             " " + std::to_string(r.shape.t) + " " + std::to_string(r.solution_id) + " " + std::to_string(r.ws_bytes) + " " + hash16(r.sol_hash) + " " +
             hash16(r.kern_hash) + buf + "\n";
    }
    return s;
}

// Parse a cache file's text against the key of THIS build.  Refuses (false + `reason`) a file of another arch, hipBLASLt version, catalog fingerprint
// or split-K setting, a file that is not an autotune cache, and any malformed row: the caller then times again and never trusts a part of it.
inline bool parse_cache(const std::string& text, const CacheKey& key, std::vector<CacheRow>& rows, std::string& reason) {
    rows.clear();
    std::istringstream in(text);
    std::string line;
    bool header = false, marker = false;
    int no = 0;
    while (std::getline(in, line)) {
        ++no;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto first = line.find_first_not_of(" \t");
        if (first == std::string::npos) continue;
        if (line[first] == '#') {
            std::istringstream c(line.substr(first + 1));
            std::string a, b;
            c >> a >> b;
            if (a == "autotune-cache") {
                if (b != "v1") {
                    reason = "autotune cache version " + b + " is not v1";
                    return false;
                }
                std::string tok;
                int sk = -1;
                while (c >> tok)
                    if (tok.rfind("splitk=", 0) == 0) sk = std::atoi(tok.c_str() + 7);
                if (sk != (key.splitk ? 1 : 0)) {
                    reason = std::string("cache was made with splitk=") + std::to_string(sk) + ", this start has splitk=" + (key.splitk ? "1" : "0");
                    return false;
                }
                marker = true;
            }
            continue;
        }
        std::string body = line.substr(first);
        std::string note;
        if (const auto h = body.find('#'); h != std::string::npos) {
            note = body.substr(h + 1);
            body.resize(h);
        }
        std::istringstream row(body);
        if (!header) {
            std::string magic, arch, c1, c2, extra;
            int version = 0;
            uint64_t cb = 0, cf = 0;
            if (!(row >> magic >> arch >> version >> c1 >> c2) || (row >> extra) || magic != "STRATA_HIPBLASLT_TUNING_V3" || c1.rfind("cat_bf16=", 0) != 0 ||
                c2.rfind("cat_f16=", 0) != 0 || !parse_hash16(c1.substr(9), cb) || !parse_hash16(c2.substr(8), cf)) {
                reason = "not a V3 tuning header at line " + std::to_string(no);
                return false;
            }
            if (arch != key.arch || version != key.version) {
                reason = "cache is for " + arch + "-hipblaslt-" + std::to_string(version) + ", this build is " + key.arch + "-hipblaslt-" + std::to_string(key.version);
                return false;
            }
            if (cb != key.cat_bf16 || cf != key.cat_f16) {
                reason = "cache catalog fingerprint cat_bf16=" + hash16(cb) + " cat_f16=" + hash16(cf) + " is not this build's (" + hash16(key.cat_bf16) + ", " +
                         hash16(key.cat_f16) + ")";
                return false;
            }
            header = true;
            continue;
        }
        std::string d, sh, kh, extra;
        long long n = 0, k = 0, ldy = 0, t = 0, sol = -1, ws = -1;
        CacheRow r;
        if (!(row >> d >> n >> k >> ldy >> t >> sol >> ws >> sh >> kh) || (row >> extra) || (d != "bf16" && d != "f16") || n <= 0 || k <= 0 || ldy < n || t <= 0 ||
            sol < 0 || ws < 0 || !parse_hash16(sh, r.sol_hash) || !parse_hash16(kh, r.kern_hash)) {
            reason = "bad cache row at line " + std::to_string(no);
            rows.clear();
            return false;
        }
        r.shape.type = d == "bf16" ? InputType::bf16 : InputType::f16;
        r.shape.n = (int) n;
        r.shape.k = (int) k;
        r.shape.ldy = (int) ldy;
        r.shape.t = (int) t;
        r.solution_id = (int) sol;
        r.ws_bytes = (uint64_t) ws;
        r.kept = note.find("outcome=kept") != std::string::npos;
        rows.push_back(r);
    }
    if (!header) {
        reason = "empty cache file";
        return false;
    }
    if (!marker) {
        reason = "no \"# autotune-cache v1\" line: not an autotune cache file";
        rows.clear();
        return false;
    }
    return true;
}

// The cache rows of this run's results (covered outcomes except Cached carry fresh data; Cached rows are kept from the old file by merge_cache_rows).
inline std::vector<CacheRow> cache_rows_from(const std::vector<AutoResult>& results) {
    std::vector<CacheRow> out;
    for (const auto& r : results) {
        if (r.outcome != AutoOutcome::Tuned && r.outcome != AutoOutcome::KeptHeuristic) continue;
        CacheRow c;
        c.shape = r.shape;
        c.solution_id = r.chosen.solution_id;
        c.ws_bytes = r.chosen.workspace;
        c.sol_hash = r.chosen.sol_hash;
        c.kern_hash = r.chosen.kern_hash;
        c.kept = r.outcome == AutoOutcome::KeptHeuristic;
        c.ms = r.ms;
        c.ms_heur = r.ms_heur;
        c.ms_blas = r.ms_blas;
        out.push_back(c);
    }
    return out;
}

// Old rows stay unless this run has a row for the same shape.
inline std::vector<CacheRow> merge_cache_rows(const std::vector<CacheRow>& old_rows, const std::vector<CacheRow>& fresh) {
    std::map<AutoShape, CacheRow> m;
    for (const auto& r : old_rows) m[r.shape] = r;
    for (const auto& r : fresh) m[r.shape] = r;
    std::vector<CacheRow> out;
    for (const auto& kv : m) out.push_back(kv.second);
    return out;
}

// The cache file may only be a file named hipblaslt-autotune-*.txt that is not the shipped / loaded table.  Never overwrites a table.
inline bool cache_target_ok(const std::string& path, const std::string& shipped_table_path, std::string& reason) {
    namespace fs = std::filesystem;
    const fs::path p(path);
    const std::string name = p.filename().string();
    TableName tn;
    if (name.rfind("hipblaslt-autotune-", 0) != 0 || parse_table_name(name, tn)) {
        reason = "the cache file name " + name + " is not hipblaslt-autotune-*.txt";
        return false;
    }
    if (!shipped_table_path.empty()) {
        std::error_code a, b;
        const fs::path x = fs::weakly_canonical(p, a), y = fs::weakly_canonical(fs::path(shipped_table_path), b);
        if ((!a && !b && x == y) || p.lexically_normal() == fs::path(shipped_table_path).lexically_normal()) {
            reason = "the cache file would overwrite the loaded tuning table";
            return false;
        }
    }
    return true;
}

// Temp file + rename in the same folder; refuses what cache_target_ok refuses.
inline bool write_cache_file(const std::string& path, const std::string& text, const std::string& shipped_table_path, std::string& err) {
    namespace fs = std::filesystem;
    if (!cache_target_ok(path, shipped_table_path, err)) return false;
    std::error_code ec;
    const fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);
    const std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) {
            err = "cannot write " + tmp;
            return false;
        }
        out << text;
        out.flush();
        if (!out) {
            err = "write failed for " + tmp;
            std::error_code ignored;
            fs::remove(tmp, ignored);
            return false;
        }
    }
    fs::rename(tmp, p, ec);
    if (ec) {
        err = "rename to " + path + " failed: " + ec.message();
        std::error_code ignored;
        fs::remove(tmp, ignored);
        return false;
    }
    return true;
}

}  // namespace strata::prefill::hipblaslt
