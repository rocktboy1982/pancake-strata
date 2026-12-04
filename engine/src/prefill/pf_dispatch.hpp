#pragma once
// Host-only logic of the per-shape dual dispatch of the prompt GEMMs (STRATA_PF_DISPATCH = off | table | auto; default off; hipBLASLt program item 8).
// No HIP types in here: gemm.cu supplies the library and our dense kernels, this file decides, so the decisions are unit-tested on a machine
// without ROCm (pf_dispatch_test.cpp).
//
// The question.  A prompt GEMM Y[T,N] = X[T,K] . W[N,K]^T can run on hipBLASLt (the tuned table / the startup autotune: the "library") or on OUR
// dense WMMA kernel (wmma_gemm.cu: pfg::kernel_bk64 and friends for f16, pfg::kernel_bk64_bf16 for bf16).  Today the order is fixed by the
// dtype: an f16 projection goes to our kernel first when STRATA_PF_GEMM=1 (before the table is consulted), a bf16 one always goes to the
// library.  Neither is the best choice for every shape (TEST_LEDGER.md T-2034: our kernel beats the library path by 0..6% on some shapes and loses on
// others).  The dispatch replaces the fixed order by a MEASURED per-shape choice: a table file written by the head-to-head harness
// (terminal/tools/hip/hl_h2h.cpp --dispatch-out: the best of ALL library algorithms against our kernel) or by the startup pass of mode `auto`
// (the library as the engine serves it today, tuning table and T5 autotune included, against our kernel).
//
// Modes.
//   off   (default, also unset / empty / 0 / false / no): nothing in this file is consulted; the dispatch order is the legacy one, byte for byte.
//   table the rows of STRATA_PF_DISPATCH_TABLE decide the shapes they cover; every other shape follows the legacy order.
//   auto  the same table is read as a cache (rows of this build only); the shapes of the seed list that no row covers are timed at engine start
//         (library as served vs our kernel, the accuracy gate and the margin of hipblaslt_autotune.hpp) and the result is written back to the file.
//
// Exactness class E1 (opt-in, default off).  Our kernels sum the K products in another order than the library's solutions (FP32 accumulation, the
// results differ in the last bits; the hipBLASEx-referenced gate allows rel_l2 <= 1e-4, max_abs <= 1e-2 and in practice measures ~1e-6).  The
// shapes pinned by STRATA_HCD_EXACT=1 (the bf16 hyper-connection down projection, N 320 K 10240 ldy 320) are never routed (is_hcd_pinned): they
// stay on their pinned path, and a table row for them is refused.  The bf16 kernel has no GPU run behind it: it is a second opt-in
// (STRATA_PF_DISPATCH_BF16=1); without it a bf16 row never takes the dense kernel.
//
// Table file (text, one row a line, '#' comments):
//   STRATA_PF_DISPATCH_TABLE_V1 <arch> <hipblaslt_version> [source=h2h|auto] [key=value ...]
//   <dtype> <N> <K> <ldy> <T> <library|dense> <library_ms> <dense_ms> [dense_kernel_name]
// A file whose arch or hipBLASLt version differs from the running build is refused as a whole (the library side of every row was measured on
// that build).  A row is found like a tuning-table row: same (dtype, N, K, ldy), the nearest T bucket (the lower on a tie).
#include "hipblaslt_autotune.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <cstdio>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace strata::prefill::pfdisp {

using hipblaslt::AutoShape;
using hipblaslt::EnvGetter;
using hipblaslt::InputType;

enum class Mode { Off, Table, Auto };
enum class Choice { Library, Dense };
enum class Route { Legacy, Library, Dense };   // Legacy = the dispatch order of a build without this file

inline const char* mode_name(Mode m) { return m == Mode::Table ? "table" : m == Mode::Auto ? "auto" : "off"; }
inline const char* choice_name(Choice c) { return c == Choice::Dense ? "dense" : "library"; }
inline const char* route_name(Route r) { return r == Route::Dense ? "dense" : r == Route::Library ? "library" : "legacy"; }

// ------------------------------------------------------------------------------------------------------------------------ switches

struct Switches {
    Mode mode = Mode::Off;          // STRATA_PF_DISPATCH
    std::string table;              // STRATA_PF_DISPATCH_TABLE: the table / cache file
    double margin_pct = 3.0;        // STRATA_PF_DISPATCH_MARGIN_PCT, 0..50: our kernel must beat the library by more than this (mode auto, and the harness)
    bool bf16 = false;              // STRATA_PF_DISPATCH_BF16: bf16 shapes may take the dense kernel (it has no GPU run yet)
    std::string note;               // a value that was not understood (the caller prints it)

    bool on() const { return mode != Mode::Off; }

    static Switches from_env(const EnvGetter& get) {
        Switches s;
        if (const char* v = get("STRATA_PF_DISPATCH"); v != nullptr && *v) {
            std::string w(v);
            std::transform(w.begin(), w.end(), w.begin(), [](unsigned char c) { return (char) std::tolower(c); });
            if (w == "table") s.mode = Mode::Table;
            else if (w == "auto") s.mode = Mode::Auto;
            else if (!hipblaslt::switch_word_off(v)) s.note += std::string("STRATA_PF_DISPATCH=") + v + " is not off, table or auto; the dispatch stays off. ";
        }
        if (const char* v = get("STRATA_PF_DISPATCH_TABLE"); v != nullptr && *v) s.table = v;
        if (const char* v = get("STRATA_PF_DISPATCH_MARGIN_PCT"); v != nullptr && *v) {
            char* end = nullptr;
            const double x = std::strtod(v, &end);
            if (end == v || *end || !(x >= 0.0) || x > 50.0)
                s.note += std::string("STRATA_PF_DISPATCH_MARGIN_PCT=") + v + " is not 0..50; using 3. ";
            else
                s.margin_pct = x;
        }
        s.bf16 = hipblaslt::switch_on(get("STRATA_PF_DISPATCH_BF16"));
        if (s.mode == Mode::Table && s.table.empty()) s.note += "STRATA_PF_DISPATCH=table without STRATA_PF_DISPATCH_TABLE: no row, the legacy dispatch order stands. ";
        if (s.mode == Mode::Auto && s.table.empty()) s.note += "STRATA_PF_DISPATCH=auto without STRATA_PF_DISPATCH_TABLE: timed in memory only, nothing is cached. ";
        return s;
    }
};

// ------------------------------------------------------------------------------------------------------------------------ eligibility

// Why our dense kernel cannot take a call (None = it can).  The rules are those of strata_pf_gemm_f16_ld / strata_pf_gemm_bf16_ld in wmma_gemm.cu
// (a unit test pins this copy against the numbers; the kernels themselves answer false for anything else, so a stale rule only costs a launch try).
enum class Ineligible { None, SmallT, SmallN, BadK, BadBeta, BadLd, BadLdy };

inline const char* ineligible_name(Ineligible w) {
    switch (w) {
        case Ineligible::None: return "none";
        case Ineligible::SmallT: return "T < 64";
        case Ineligible::SmallN: return "N too small";
        case Ineligible::BadK: return "K not a multiple of the tile";
        case Ineligible::BadBeta: return "beta not 0 or 1";
        case Ineligible::BadLd: return "row stride not a multiple of 8 or below K";
        case Ineligible::BadLdy: return "ldy below N";
    }
    return "none";
}

// f16: T >= 64, N >= 512, K a multiple of 32 (the BK 32 kernels; the BK 64 one needs a multiple of 64 and is chosen inside the kernel file), strides
// multiples of 8.  bf16: T >= 64, N >= 1024, K a multiple of 64 (the only bf16 kernel is the 128 x 256 BK 64 one).  ldx = 0 means K.
inline Ineligible dense_ineligible(InputType type, int64_t t, int64_t n, int64_t k, int64_t ldy, int64_t ldx, float beta) {
    if (beta != 0.0f && beta != 1.0f) return Ineligible::BadBeta;
    if (t < 64) return Ineligible::SmallT;
    const bool bf = type == InputType::bf16;
    if (n < (bf ? 1024 : 512)) return Ineligible::SmallN;
    const int64_t kmul = bf ? 64 : 32;
    if (k < kmul || k % kmul != 0) return Ineligible::BadK;
    const int64_t lx = ldx > 0 ? ldx : k;
    if (lx < k || lx % 8 != 0) return Ineligible::BadLd;
    if (ldy > 0 && ldy < n) return Ineligible::BadLdy;
    return Ineligible::None;
}

// ------------------------------------------------------------------------------------------------------------------------ table

struct Row {
    AutoShape shape;
    Choice choice = Choice::Library;
    double library_ms = 0.0, dense_ms = 0.0;
    std::string dense_kernel;   // name of the kernel that was timed ("" = unknown)
};

struct TableKey {
    std::string arch;
    int version = 0;
};

struct TableReport {
    bool header_ok = false;
    std::string reason;                       // why the whole file was refused
    size_t rows = 0, dense = 0, library = 0;  // rows kept, of those routed to each side
    size_t bad_syntax = 0, ineligible = 0, pinned = 0, bf16_off = 0, duplicates = 0;
    std::string source;                       // "h2h" / "auto" / ""
};

inline std::string format_header(const TableKey& key, const char* source) {
    return "STRATA_PF_DISPATCH_TABLE_V1 " + key.arch + " " + std::to_string(key.version) + " source=" + source;
}

inline std::string format_row(const Row& r) {
    char ms[64];
    std::snprintf(ms, sizeof ms, " %.5f %.5f", r.library_ms, r.dense_ms);
    return std::string(hipblaslt::dtype_name(r.shape.type)) + " " + std::to_string(r.shape.n) + " " + std::to_string(r.shape.k) + " " +
           std::to_string(r.shape.ldy) + " " + std::to_string(r.shape.t) + " " + choice_name(r.choice) + ms +
           (r.dense_kernel.empty() ? "" : " " + r.dense_kernel);
}

inline std::string format_table(const TableKey& key, const char* source, const std::vector<Row>& rows) {
    std::string out = format_header(key, source) + "\n# dtype N K ldy T choice library_ms dense_ms [dense_kernel]\n";
    std::vector<Row> sorted = rows;
    std::sort(sorted.begin(), sorted.end(), [](const Row& a, const Row& b) { return a.shape < b.shape; });
    for (const Row& r : sorted) out += format_row(r) + "\n";
    return out;
}

// Parse a table.  `bf16_ok`: the bf16 switch; `hcd_exact_on`: STRATA_HCD_EXACT=1.  Returns false (rows empty, report.reason set) when the file is not a
// table of THIS build; rows that are unusable are counted in the report and dropped.  A dense row for a shape the kernel cannot take is dropped as
// `ineligible` (at the row's own T bucket: a call of another T is checked again at the call), never kept as a library row.
inline bool parse_table(const std::string& text, const TableKey& key, bool bf16_ok, bool hcd_exact_on, std::vector<Row>& rows, TableReport& rep) {
    rows.clear();
    rep = TableReport{};
    std::istringstream in(text);
    std::string line;
    bool have_header = false;
    std::set<AutoShape> seen;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto hash = line.find('#');
        if (hash != std::string::npos) line.resize(hash);
        std::istringstream cols(line);
        std::string first;
        if (!(cols >> first)) continue;
        if (!have_header) {
            if (first != "STRATA_PF_DISPATCH_TABLE_V1") {
                rep.reason = "no STRATA_PF_DISPATCH_TABLE_V1 header line";
                return false;
            }
            std::string arch, tok;
            int version = 0;
            if (!(cols >> arch >> version)) {
                rep.reason = "header line without arch and hipBLASLt version";
                return false;
            }
            while (cols >> tok)
                if (tok.rfind("source=", 0) == 0) rep.source = tok.substr(7);
            if (arch != key.arch || version != key.version) {
                rep.reason = "table of " + arch + " hipBLASLt " + std::to_string(version) + ", this build is " + key.arch + " " + std::to_string(key.version);
                return false;
            }
            have_header = true;
            rep.header_ok = true;
            continue;
        }
        std::string ch;
        long long n = 0, k = 0, ldy = 0, t = 0;
        double lms = 0.0, dms = 0.0;
        std::string kernel;
        if (!(cols >> n >> k >> ldy >> t >> ch >> lms >> dms) || (first != "bf16" && first != "f16") || (ch != "dense" && ch != "library") || n <= 0 || k <= 0 ||
            t <= 0 || ldy < n || n > 1000000 || k > 1000000 || ldy > 10000000 || t > 10000000 || !(lms >= 0.0) || !(dms >= 0.0)) {
            ++rep.bad_syntax;
            continue;
        }
        cols >> kernel;
        Row r;
        r.shape.type = first == "bf16" ? InputType::bf16 : InputType::f16;
        r.shape.n = (int) n;
        r.shape.k = (int) k;
        r.shape.ldy = (int) ldy;
        r.shape.t = (int) t;
        r.choice = ch == "dense" ? Choice::Dense : Choice::Library;
        r.library_ms = lms;
        r.dense_ms = dms;
        r.dense_kernel = kernel;
        if (hipblaslt::is_hcd_pinned(r.shape, hcd_exact_on)) {
            ++rep.pinned;
            continue;
        }
        if (r.choice == Choice::Dense) {
            if (r.shape.type == InputType::bf16 && !bf16_ok) {
                ++rep.bf16_off;
                continue;
            }
            if (dense_ineligible(r.shape.type, r.shape.t, r.shape.n, r.shape.k, r.shape.ldy, 0, 0.0f) != Ineligible::None) {
                ++rep.ineligible;
                continue;
            }
        }
        if (!seen.insert(r.shape).second) {
            ++rep.duplicates;
            continue;
        }
        rows.push_back(r);
        ++rep.rows;
        (r.choice == Choice::Dense ? rep.dense : rep.library) += 1;
    }
    if (!have_header) {
        rep.reason = "empty file";
        return false;
    }
    return true;
}

// ------------------------------------------------------------------------------------------------------------------------ decision

// The margin rule of the whole program: the library is the incumbent and our kernel replaces it only when it is faster by more than margin_pct
// (margin_pct 0: any faster).  Both times must be real (> 0); otherwise the library stays.  hipblaslt_timing.hpp keeps_incumbent is the one copy.
inline Choice decide(double library_ms, double dense_ms, double margin_pct) {
    if (!(library_ms > 0.0) || !(dense_ms > 0.0)) return Choice::Library;
    if (!(dense_ms < library_ms)) return Choice::Library;
    return tune_logic::keeps_incumbent(library_ms, dense_ms, margin_pct) ? Choice::Library : Choice::Dense;
}

// The choice of an autotune_shape result over the two candidates {0 = library as served, 1 = dense}: dense only when the loop TUNED to candidate 1
// (it passed the accuracy gate and beat the incumbent by the margin); everything else leaves the library.
inline Choice choice_of(const hipblaslt::AutoResult& r) { return r.outcome == hipblaslt::AutoOutcome::Tuned && r.cand == 1 ? Choice::Dense : Choice::Library; }

// A result row of the auto pass (only a covered result is a row: a shape the loop could not decide stays on the legacy order).
inline bool row_of(const hipblaslt::AutoResult& r, const char* dense_kernel, Row& out) {
    if (!hipblaslt::autotune_covers(r.outcome)) return false;
    out.shape = r.shape;
    out.choice = choice_of(r);
    out.dense_ms = r.outcome == hipblaslt::AutoOutcome::Tuned && r.cand == 1 ? r.ms : 0.0;
    out.library_ms = r.outcome == hipblaslt::AutoOutcome::Tuned && r.cand == 1 ? r.ms_heur : r.ms;
    out.dense_kernel = dense_kernel;
    return true;
}

// ------------------------------------------------------------------------------------------------------------------------ the router

class Dispatch {
public:
    void configure(const Switches& sw, bool hcd_exact_on) {
        sw_ = sw;
        hcd_exact_ = hcd_exact_on;
    }
    const Switches& switches() const { return sw_; }
    bool on() const { return sw_.on(); }
    void put(const Row& r) { lookup_.put(r.shape, r); }
    size_t size() const { return lookup_.size(); }
    const Row* find(InputType type, int n, int k, int ldy, int t) const { return lookup_.closest(type, n, k, ldy, t); }

    // The route of one call.  Legacy: not this file's call (mode off, a pinned shape, no row, bf16 without its switch).  A dense row whose call
    // shape the kernel cannot take (a T bucket row used for a smaller chunk) is the library: it is what the legacy order ends on too.
    Route route(InputType type, int64_t t, int64_t n, int64_t k, int64_t ldy, int64_t ldx, float beta) const {
        if (!sw_.on() || t <= 0 || n <= 0 || k <= 0 || t > INT32_MAX || n > INT32_MAX || k > INT32_MAX || ldy > INT32_MAX) return Route::Legacy;
        const int64_t ld = ldy > 0 ? ldy : n;
        AutoShape probe;
        probe.type = type;
        probe.n = (int) n;
        probe.k = (int) k;
        probe.ldy = (int) ld;
        probe.t = (int) t;
        if (hipblaslt::is_hcd_pinned(probe, hcd_exact_)) return Route::Legacy;
        if (type == InputType::bf16 && !sw_.bf16) return Route::Legacy;
        const Row* row = lookup_.closest(type, (int) n, (int) k, (int) ld, (int) t);
        if (row == nullptr) return Route::Legacy;
        if (row->choice == Choice::Library) return Route::Library;
        return dense_ineligible(type, t, n, k, ld, ldx, beta) == Ineligible::None ? Route::Dense : Route::Library;
    }

private:
    Switches sw_;
    bool hcd_exact_ = false;
    hipblaslt::AutoLookup<Row> lookup_;
};

// ------------------------------------------------------------------------------------------------------------------------ the auto plan

struct AutoPlan {
    std::vector<AutoShape> shapes;      // to time, largest FLOPs first
    size_t covered = 0;                 // a loaded row already decides the shape
    size_t ineligible = 0;              // our kernel cannot take it: no point timing
    size_t pinned = 0;                  // STRATA_HCD_EXACT
    size_t bf16_off = 0;                // bf16 shape without STRATA_PF_DISPATCH_BF16
    size_t skipped_memory = 0;          // over the scratch cap
    std::vector<AutoShape> shapes_skipped_memory;   // the same shapes, for the log lines
};

// What the auto pass reports (the engine glue fills it, auto_line prints it).
struct PfAutoSummary {
    int dense = 0, library = 0, no_result = 0;
    AutoPlan plan;
    double seconds = 0.0;
};

// Which shapes the auto pass times: the built-in seed list (hipblaslt::builtin_seed_shapes) plus extra shapes, minus what a loaded row covers (the
// same (dtype, N, K, ldy, T) exactly: a cache row of another T does not cover this bucket), minus what our kernel cannot take, the pinned shape,
// bf16 without its switch and what does not fit the scratch cap.  FLOPs descending, then the shape order.
inline AutoPlan plan_auto(const std::vector<AutoShape>& seeds, const std::vector<Row>& loaded, bool bf16_ok, bool hcd_exact_on, uint64_t max_bytes) {
    AutoPlan plan;
    std::set<AutoShape> have;
    for (const Row& r : loaded) have.insert(r.shape);
    std::set<AutoShape> seen;
    for (const AutoShape& s : seeds) {
        if (!seen.insert(s).second) continue;
        if (hipblaslt::is_hcd_pinned(s, hcd_exact_on)) { ++plan.pinned; continue; }
        if (s.type == InputType::bf16 && !bf16_ok) { ++plan.bf16_off; continue; }
        if (dense_ineligible(s.type, s.t, s.n, s.k, s.ldy, 0, 0.0f) != Ineligible::None) { ++plan.ineligible; continue; }
        if (have.count(s)) { ++plan.covered; continue; }
        if (s.min_bytes() > max_bytes) { ++plan.skipped_memory; plan.shapes_skipped_memory.push_back(s); continue; }
        plan.shapes.push_back(s);
    }
    std::stable_sort(plan.shapes.begin(), plan.shapes.end(), [](const AutoShape& a, const AutoShape& b) {
        if (a.flops() != b.flops()) return a.flops() > b.flops();
        return a < b;
    });
    return plan;
}

// Rows of the file merged with the fresh ones: a fresh row replaces the old row of the same shape.
inline std::vector<Row> merge_rows(const std::vector<Row>& old_rows, const std::vector<Row>& fresh) {
    std::map<AutoShape, Row> m;
    for (const Row& r : old_rows) m[r.shape] = r;
    for (const Row& r : fresh) m[r.shape] = r;
    std::vector<Row> out;
    for (auto& kv : m) out.push_back(kv.second);
    return out;
}

// ------------------------------------------------------------------------------------------------------------------------ writing (mode auto)

// Mode auto writes its rows back, so it may only write a file named pf-dispatch-*.txt that is not the loaded tuning table (never an arbitrary file,
// never a table).  Reading has no name rule: a table of the harness (hl_h2h --dispatch-out) can have any name.
inline bool write_target_ok(const std::string& path, const std::string& tuning_table_path, std::string& reason) {
    namespace fs = std::filesystem;
    const fs::path p(path);
    const std::string name = p.filename().string();
    if (name.rfind("pf-dispatch-", 0) != 0 || name.size() < 17 || name.compare(name.size() - 4, 4, ".txt") != 0) {
        reason = "the file name " + name + " is not pf-dispatch-*.txt (mode auto writes only such a file; the file is read as it is)";
        return false;
    }
    if (!tuning_table_path.empty()) {
        std::error_code a, b;
        const fs::path x = fs::weakly_canonical(p, a), y = fs::weakly_canonical(fs::path(tuning_table_path), b);
        if ((!a && !b && x == y) || p.lexically_normal() == fs::path(tuning_table_path).lexically_normal()) {
            reason = "the file would overwrite the loaded tuning table";
            return false;
        }
    }
    return true;
}

// Temp file + rename in the same folder; refuses what write_target_ok refuses.
inline bool write_file(const std::string& path, const std::string& text, const std::string& tuning_table_path, std::string& err) {
    namespace fs = std::filesystem;
    if (!write_target_ok(path, tuning_table_path, err)) return false;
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
        std::error_code ignored;
        fs::remove(p, ignored);
        ec.clear();
        fs::rename(tmp, p, ec);
    }
    if (ec) {
        err = "cannot rename " + tmp + " to " + path + ": " + ec.message();
        return false;
    }
    return true;
}

// ------------------------------------------------------------------------------------------------------------------------ lines

inline std::string report_line(const Switches& sw, const std::string& file, const TableKey& key, const TableReport& rep, bool file_read) {
    std::string s = std::string("pf dispatch: mode=") + mode_name(sw.mode) + " file=" + (file.empty() ? "(none)" : file) + " arch=" + key.arch +
                    " version=" + std::to_string(key.version) + " bf16=" + (sw.bf16 ? "on" : "off") + " margin_pct=" + std::to_string((int) sw.margin_pct);
    if (!file_read) return s + " rows=0 (no file read)";
    if (!rep.header_ok) return s + " rows=0 refused: " + rep.reason;
    return s + " rows=" + std::to_string(rep.rows) + " dense=" + std::to_string(rep.dense) + " library=" + std::to_string(rep.library) +
           " rejected(syntax=" + std::to_string(rep.bad_syntax) + " ineligible=" + std::to_string(rep.ineligible) + " pinned_hcd_exact=" +
           std::to_string(rep.pinned) + " bf16_off=" + std::to_string(rep.bf16_off) + " duplicate=" + std::to_string(rep.duplicates) + ")" +
           (rep.source.empty() ? "" : " source=" + rep.source);
}

inline std::string auto_line(const AutoPlan& p, int dense, int library, int no_result, bool cache_written, double seconds) {
    char sec[32];
    std::snprintf(sec, sizeof sec, "%.2f", seconds);
    return "pf dispatch auto: planned=" + std::to_string(p.shapes.size()) + " dense=" + std::to_string(dense) + " library=" + std::to_string(library) +
           " no_result=" + std::to_string(no_result) + " covered_by_file=" + std::to_string(p.covered) + " ineligible=" + std::to_string(p.ineligible) +
           " pinned_hcd_exact=" + std::to_string(p.pinned) + " bf16_off=" + std::to_string(p.bf16_off) + " skipped_memory=" + std::to_string(p.skipped_memory) +
           " cache_written=" + (cache_written ? "1" : "0") + " seconds=" + sec;
}

inline std::string decision_line(const hipblaslt::AutoResult& r, const Row* row) {
    std::string s = "pf dispatch auto: " + hipblaslt::shape_text(r.shape) + " -> ";
    if (row == nullptr) return s + "not decided (" + hipblaslt::autotune_outcome_name(r.outcome) + (r.note.empty() ? "" : ": " + r.note) + ")";
    char buf[96];
    if (row->choice == Choice::Dense) std::snprintf(buf, sizeof buf, " (library %.4f ms, dense %.4f ms)", row->library_ms, row->dense_ms);
    else std::snprintf(buf, sizeof buf, " (library %.4f ms; dense not faster than the margin)", row->library_ms);
    return s + choice_name(row->choice) + buf;
}

}  // namespace strata::prefill::pfdisp
