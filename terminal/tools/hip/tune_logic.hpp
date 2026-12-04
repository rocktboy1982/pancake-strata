// tune_logic.hpp - the pure (no HIP, no GPU) parts of tune_hipblaslt's opt-in modes (--all-algos, --measure amd, --min-margin-pct, census).
// Header only so that terminal/tools/hip/test_tune_logic.cpp can compile and run it on any host compiler.  Nothing here is used by the legacy
// (default) tuner path.  Not measured anywhere: these are helpers, the timings come from the box.
#pragma once
#include "../../../engine/src/prefill/hipblaslt_timing.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace tune_logic {

// Median, halving_select, keeps_incumbent, splitmix64, shuffled_order, rotation_sets and within_cap live in the engine's
// hipblaslt_timing.hpp (shared with the startup autotune: one copy).

// One timed candidate of a case.
struct Cand {
    int heuristic_index = -1;     // position in the library's heuristic list, -1 when it came only from getAllAlgos
    int solution_id = -1;
    size_t workspace = 0;         // workspace the candidate needs
    double ms = 0.0;              // final time (median of batch means in amd mode)
};

// Heuristic top-N membership (N = 16 by default: the legacy tuner's MAX_ALGOS).
inline bool in_heuristic_top(const Cand &c, int top_n = 16) { return c.heuristic_index >= 0 && c.heuristic_index < top_n; }

struct Pick {
    int best = -1;                // index into cands of the row to write, -1 when none
    int overall = -1;             // fastest candidate regardless of the engine workspace cap
    bool needs_more_workspace = false;   // the overall winner needs more than engine_cap (the row written is the best within the cap)
    bool kept_incumbent = false;
    bool incumbent_missing = false;      // an incumbent id was given but is not among the timed candidates
};

// Choose the row to write.  `engine_cap` is the workspace the engine really provides; `incumbent_id` < 0 = none;
// margin_pct 0 = legacy winner rule.  Ties on time go to the lower index (the legacy `mean < best` strict rule).
inline Pick pick_row(const std::vector<Cand> &cands, size_t engine_cap, int incumbent_id, double margin_pct) {
    Pick p;
    for (size_t i = 0; i < cands.size(); ++i) {
        if (p.overall < 0 || cands[i].ms < cands[(size_t)p.overall].ms) p.overall = (int)i;
        if (cands[i].workspace <= engine_cap && (p.best < 0 || cands[i].ms < cands[(size_t)p.best].ms)) p.best = (int)i;
    }
    if (p.overall >= 0 && p.best >= 0 && cands[(size_t)p.overall].workspace > engine_cap &&
        cands[(size_t)p.overall].ms < cands[(size_t)p.best].ms)
        p.needs_more_workspace = true;
    if (incumbent_id >= 0 && p.best >= 0) {
        int inc = -1;
        for (size_t i = 0; i < cands.size(); ++i)
            if (cands[i].solution_id == incumbent_id && cands[i].workspace <= engine_cap) { inc = (int)i; break; }
        if (inc < 0) p.incumbent_missing = true;
        else if (inc != p.best && keeps_incumbent(cands[(size_t)inc].ms, cands[(size_t)p.best].ms, margin_pct)) {
            p.best = inc; p.kept_incumbent = true;
        }
    }
    return p;
}

// Rank (1 = fastest) of candidate `idx` by time among cands; ties by lower index.
inline int rank_by_time(const std::vector<Cand> &cands, size_t idx) {
    int r = 1;
    for (size_t i = 0; i < cands.size(); ++i)
        if (i != idx && (cands[i].ms < cands[idx].ms || (cands[i].ms == cands[idx].ms && i < idx))) ++r;
    return r;
}

// The census line (one per case in the extended modes).  Fields are fixed so that report scripts can parse it.
//   winner_*            the fastest candidate of the case (regardless of the engine workspace cap)
//   written_rank_by_time rank (1 = fastest) of the row that goes to the table (>1 when the incumbent was kept or the winner needs more workspace)
//   heuristic0_rank_by_time rank by time of the library's first heuristic answer (-1 when it was not timed)
inline std::string rank_json(const std::string &dtype, int t, int n, int k, int ldy, int winner_heuristic_index, bool in_top16,
                             int written_rank_by_time, int heuristic0_rank_by_time, int candidates) {
    std::ostringstream o;
    o << "rank_json={\"dtype\":\"" << dtype << "\",\"T\":" << t << ",\"N\":" << n << ",\"K\":" << k << ",\"ldy\":" << ldy
      << ",\"winner_heuristic_index\":" << winner_heuristic_index << ",\"in_heuristic_top16\":" << (in_top16 ? "true" : "false")
      << ",\"winner_rank_by_time\":" << written_rank_by_time << ",\"heuristic0_rank_by_time\":" << heuristic0_rank_by_time
      << ",\"candidates\":" << candidates << "}";
    return o.str();
}

// Incumbent table: "STRATA_HIPBLASLT_TUNING_V1 arch version" header, then "dtype N K ldy T solution_id" rows (the format tune_hipblaslt writes).
struct PrevKey {
    std::string dtype; int n, k, ldy, t;
    bool operator<(const PrevKey &o) const { return std::tie(dtype, n, k, ldy, t) < std::tie(o.dtype, o.n, o.k, o.ldy, o.t); }
};
inline std::map<PrevKey, int> parse_table(const std::string &text) {
    std::map<PrevKey, int> out;
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#' || line.rfind("STRATA_HIPBLASLT_TUNING_V", 0) == 0) continue;
        std::istringstream is(line);
        PrevKey k; int id;
        if ((is >> k.dtype >> k.n >> k.k >> k.ldy >> k.t >> id) && (k.dtype == "bf16" || k.dtype == "f16")) out[k] = id;
    }
    return out;
}

}  // namespace tune_logic
