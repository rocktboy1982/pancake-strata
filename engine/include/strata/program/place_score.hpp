#pragma once
// STRATA_ADAPT_PLACE=1|2 (opt-in, default off; code lead C of the IQ3_S work): a COST-WEIGHTED admission / victim rule for the adaptive tier.
//
// Why: the tier picks its swaps by usage counts alone (candidate count - victim count >= a margin).  In the resident RAM mode (IQ3_S, 2.05 MB
// experts) every swap costs ~0.3 ms of host time (H2D, plus D2H copy-back and a host memcpy commit when the victim has no RAM duplicate), so a
// swap whose expected saving over the next stretch of windows is smaller than that is a loss, and a victim without a duplicate costs 2-3x more
// than one with (STRATA_RESIDENT_DUP; FileExpertSource::has_resident(layer, victim) is the "clean" predicate).
//
// What: a pure function (no clock, no GPU, no engine) over the swaps the existing rule already chose.  For a swap (candidate c replaces victim v):
//     score(e)   = rate(e) * cpu_us(e)             the CPU time per window the expert costs while it stays a CPU expert (hits/window x host us per eval)
//     benefit    = (score(c) - score(v)) * H       what the swap saves over H windows (the expected residence; STRATA_PLACE_HORIZON, 64)
//     cost       = h2d_us + (v clean ? 0 : d2h_us + commit_us)
//     admit iff  score(c) > hyst * score(v)   (the incumbent is beaten by 30%: STRATA_PLACE_HYST=1.3, as llama.cpp PR #26563)
//           and  benefit > cost                (the swap pays for itself within the horizon)
// The admitted swaps are ranked by benefit, best first; among swaps whose benefit is within `tie` (10%) of the best remaining one a CLEAN-victim
// swap goes first (it costs less to do, and the cap that follows keeps the first N).  The guard (STRATA_ADAPT_COST_GUARD) caps the count after
// this filter; its logic is untouched.  Unset: on() is false and the caller never calls rank() (the default path is the old code, byte for byte).
// Placement / timing only: the same experts are computed, the output is unchanged.
//
// Units: rate is hits per decode window, cpu_us microseconds per expert evaluation on the CPU, the copy costs microseconds.  The constants are
// measured on the IQ3_S slot (2.05 MB): H2D ~85 us, D2H ~85 us, commit ~170 us, one CPU evaluation ~100 us; the caller scales them by the blob
// size of the layer (they differ per layer in a pack with several block sizes).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace strata::program::place {

inline constexpr double kRefBlobBytes = 2.05e6;   // the reference slot the default constants are measured on

struct Cfg {
    int mode = 0;            // 0 off, 1 resident RAM mode only, 2 every mode
    double h2d_us = 85.0;    // STRATA_PLACE_H2D_US    host -> device copy of one slot (reference blob)
    double d2h_us = 85.0;    // STRATA_PLACE_D2H_US    device -> host copy back of an unclean victim
    double commit_us = 170.0;// STRATA_PLACE_COMMIT_US host memcpy commit of an unclean victim
    double cpu_us = 100.0;   // STRATA_PLACE_CPU_US    one CPU evaluation of an expert (reference blob)
    double horizon = 64.0;   // STRATA_PLACE_HORIZON   windows a swap is credited for
    double hyst = 1.3;       // STRATA_PLACE_HYST      the candidate must beat the victim by this factor
    double tie = 0.10;       // benefits within this fraction count as equal: a clean victim goes first
};

/// "1" / "2": that mode; anything else: off (a mistyped switch changes nothing).
inline int parse_mode(const char* v) { return v != nullptr && v[0] >= '1' && v[0] <= '2' && v[1] == '\0' ? v[0] - '0' : 0; }
/// A positive finite number, else `def`.
inline double parse_pos(const char* v, double def, double lo, double hi) {
    if (v == nullptr || v[0] == '\0') return def;
    char* e = nullptr;
    const double x = std::strtod(v, &e);
    return (e != v && *e == '\0' && x >= lo && x <= hi) ? x : def;
}
inline Cfg cfg_from_env() {
    Cfg c;
    c.mode = parse_mode(std::getenv("STRATA_ADAPT_PLACE"));
    if (c.mode == 0) return c;   // off: nothing else is read
    c.h2d_us = parse_pos(std::getenv("STRATA_PLACE_H2D_US"), c.h2d_us, 0.0, 1e6);
    c.d2h_us = parse_pos(std::getenv("STRATA_PLACE_D2H_US"), c.d2h_us, 0.0, 1e6);
    c.commit_us = parse_pos(std::getenv("STRATA_PLACE_COMMIT_US"), c.commit_us, 0.0, 1e6);
    c.cpu_us = parse_pos(std::getenv("STRATA_PLACE_CPU_US"), c.cpu_us, 0.001, 1e6);
    c.horizon = parse_pos(std::getenv("STRATA_PLACE_HORIZON"), c.horizon, 1.0, 1e6);
    c.hyst = parse_pos(std::getenv("STRATA_PLACE_HYST"), c.hyst, 1.0, 100.0);
    return c;
}

/// One swap the existing rule chose.  The costs are absolute microseconds for this swap's blob.
struct Item {
    double rate_c = 0, rate_v = 0;     // hits per window of the candidate and of the victim
    double cpu_us_c = 0, cpu_us_v = 0; // host us of one CPU evaluation of each
    double h2d_us = 0, d2h_us = 0, commit_us = 0;
    bool clean = false;                // the victim has a RAM copy already: no copy back, no commit
    bool spare = false;                // an unclean victim with a spare RAM slot free (STRATA_RESIDENT_SPARE): D2H into it, no commit memcpy
};

struct Verdict {
    bool admit = false;
    double score_c = 0, score_v = 0;   // us of CPU time per window
    double benefit_us = 0;             // over the horizon
    double cost_us = 0;
};

inline double swap_cost_us(const Item& it) { return it.h2d_us + (it.clean ? 0.0 : it.d2h_us + (it.spare ? 0.0 : it.commit_us)); }

inline Verdict judge(const Cfg& c, const Item& it) {
    Verdict v;
    v.score_c = it.rate_c * it.cpu_us_c;
    v.score_v = it.rate_v * it.cpu_us_v;
    v.benefit_us = (v.score_c - v.score_v) * c.horizon;
    v.cost_us = swap_cost_us(it);
    v.admit = v.score_c > c.hyst * v.score_v && v.benefit_us > v.cost_us;
    return v;
}

struct Stats {
    long long candidates = 0, admitted = 0, dropped = 0, clean_victims = 0;   // clean_victims: among the admitted
    void add(const Stats& o) { candidates += o.candidates; admitted += o.admitted; dropped += o.dropped; clean_victims += o.clean_victims; }
};

inline std::string line(const Stats& s) {
    char b[160];
    std::snprintf(b, sizeof b, "placement: candidates %lld, admitted %lld, dropped %lld (net negative), clean victims %lld",
                  s.candidates, s.admitted, s.dropped, s.clean_victims);
    return b;
}

/// The admitted items' indices, ranked: benefit descending, but among the items within `tie` of the best remaining benefit a clean victim goes
/// first (the earliest of them in benefit order); ties in everything else keep the input order (deterministic).
inline std::vector<size_t> rank(const Cfg& c, const std::vector<Item>& items, Stats* st = nullptr) {
    std::vector<size_t> idx;
    std::vector<double> ben(items.size(), 0.0);
    Stats s;
    s.candidates = (long long) items.size();
    for (size_t i = 0; i < items.size(); ++i) {
        const Verdict v = judge(c, items[i]);
        ben[i] = v.benefit_us;
        if (v.admit) idx.push_back(i);
        else ++s.dropped;
    }
    std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return ben[a] > ben[b]; });
    std::vector<size_t> out;
    out.reserve(idx.size());
    std::vector<uint8_t> taken(idx.size(), 0);
    size_t first = 0;
    while (first < idx.size()) {
        if (taken[first]) { ++first; continue; }
        const double top = ben[idx[first]];
        size_t pick = first;
        if (!items[idx[first]].clean) {
            for (size_t j = first + 1; j < idx.size() && ben[idx[j]] >= top * (1.0 - c.tie); ++j)
                if (!taken[j] && items[idx[j]].clean) { pick = j; break; }
        }
        taken[pick] = 1;
        out.push_back(idx[pick]);
    }
    s.admitted = (long long) out.size();
    for (size_t i : out) if (items[i].clean) ++s.clean_victims;
    if (st != nullptr) *st = s;
    return out;
}

/// The hook generate.cpp calls on the swap list the existing rule built (after its own sort, before the cap).  `V` is a vector of structs with
/// `layer`, `in`, `out`; `usage` is the decayed per-(layer, expert) count the rule used; `rate_scale` turns a count into hits per window
/// ((1 - decay) / adapt_every); `clean(layer, out)` the victim predicate; `blob_bytes(layer)` the slot size.  Rewrites `swaps` in place to the
/// admitted, ranked list and adds to `tot`.  Not called when the switch is off.
struct NoSpare { bool operator()(int64_t) const { return false; } };
/// `spare(layer)`: a spare RAM slot of that layer's blob size is free (STRATA_RESIDENT_SPARE).  An unclean victim then costs H2D + D2H only.
template <class V, class Clean, class Bytes, class Spare = NoSpare>
inline void apply(const Cfg& c, V& swaps, const float* usage, int64_t n_expert, double rate_scale, Clean clean, Bytes blob_bytes, Stats& tot,
                  Spare spare = Spare()) {
    std::vector<Item> items;
    items.reserve(swaps.size());
    for (const auto& s : swaps) {
        const double k = std::max(1.0, (double) blob_bytes((int64_t) s.layer)) / kRefBlobBytes;
        Item it;
        it.rate_c = (double) usage[(size_t) s.layer * (size_t) n_expert + (size_t) s.in] * rate_scale;
        it.rate_v = (double) usage[(size_t) s.layer * (size_t) n_expert + (size_t) s.out] * rate_scale;
        it.cpu_us_c = it.cpu_us_v = c.cpu_us * k;
        it.h2d_us = c.h2d_us * k;
        it.d2h_us = c.d2h_us * k;
        it.commit_us = c.commit_us * k;
        it.clean = clean((int64_t) s.layer, (int64_t) s.out);
        it.spare = !it.clean && spare((int64_t) s.layer);
        items.push_back(it);
    }
    Stats st;
    const std::vector<size_t> order = rank(c, items, &st);
    V out;
    out.reserve(order.size());
    for (size_t i : order) out.push_back(swaps[i]);
    swaps = std::move(out);
    tot.add(st);
}

}  // namespace strata::program::place
