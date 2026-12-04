#pragma once
// MOD_PLAN F5, STRATA_VERIFY_ECAP=<n> (opt-in, changes the output): cap the CPU experts that only the DRAFT rows of a
// verify window need.  After jmnargi/Strata-V100 24894e676b, 7c5041c358 and 376355453f ("relaxed MTP", upstream PR
// #3545).  That version caps the whole speculative tail on the GPU: token 0 keeps its K picks and the tail keeps the top
// N-K entries of the window.  This port caps each draft row and counts only the experts outside VRAM, because pancake's
// cost is the CPU pool's expert bytes, not the GPU's.
//
// Row 0 of a window is never touched: its input is the last committed token and its output is always committed.  Rows
// 1..T-1 take draft tokens, and their outputs count only when the drafts before them are accepted.  The rule for one pool
// call (one token group of one decode window, entry token * k + j in routing order):
//   1. every missed expert (not in the VRAM tier) of the committed rows (local rows < first) is read;
//   2. each draft row, in window order, walks its missed entries in routing order.  The native router writes a token's
//      top-k by descending routing weight (route_row: rank 0 first, ties to the lower expert id), so this is weight order.
//      Under STRATA_ROUTE_PRIOR it is the biased selection order.  An expert that is already read costs nothing and is
//      kept.  A new expert is read only while the row has added fewer than `cap` new experts;
//   3. an entry whose expert is still unread is dropped.  The expert pool neither copies nor computes it, its row is zero
//      (the STRATA_ROUTE_TAIL_SKIP path, kind -2) and the other routing weights stay as routed (no renormalisation).
// So the CPU reads at most `cap` experts per draft row on top of what the committed row needs.  A draft row always keeps
// every VRAM expert and its `cap` best missed ones, and an entry of an expert that is read anyway is never dropped.
// cap 0: a draft row reads no CPU expert of its own (it keeps its VRAM experts and the ones row 0 reads).
//
// Lossy: a dropped expert can flip a draft row's pick and the draft acceptance; the emitted token of an accepted draft row
// and the K/V and recurrent state it commits are then computed without the dropped experts.  jmnargi's lesson
// (376355453f): a cap far too tight broke 12 of 20 tool-calling turns, so the token-forcing and task gates come first.
#include <cstdint>
#include <cstdlib>

namespace strata::core {

/// STRATA_VERIFY_ECAP's value: -1 unset or empty (off), -2 not a whole number in [0, 64), else the cap per draft row.
inline int verify_ecap_parse(const char* v) {
    if (v == nullptr || v[0] == '\0') return -1;
    char* end = nullptr;
    const long c = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || c < 0 || c >= 64) return -2;
    return (int) c;
}

/// PER-REQUEST override of the cap (pancake STRATA_REQUEST_ECAP=1, default off = no change; MOD_PLAN dual-mode, serve/request_policy.py).  A request may
/// say `ecap=<n>` (a scalar cap, the lossy "fast" mode of that one request) or `ecap=off` (exact, even on a server started with STRATA_VERIFY_ECAP,
/// _ROWS, _MINP or STRATA_WINDOW_POLICY); without the key the start-up rules stand unchanged.  kEcapRequestNone: the request said nothing.
/// The result is the scalar cap this request's decode windows use, -1 = none (exact).  `init_cap` is what the start-up gave (Verifier::ecap(): the
/// scalar, or 0 when only a list / gate / policy is set); `allowed` false when the engine refuses a cap (--remote-expert-opt, STRATA_ROUTE_TAIL_RENORM:
/// not tested together); `k` the experts a row names (a cap of k or more never drops one).  A request's number replaces the whole start-up rule set
/// (list, confidence gate, window policy) for that request: one scalar, the rule the +92% / +40% edit rows (T-2007) were measured with.
constexpr int kEcapRequestNone = -2;
inline int verify_ecap_effective(int init_cap, int request, bool allowed, int k) {
    if (request == kEcapRequestNone) return init_cap;
    if (request < 0 || !allowed || request >= k) return -1;
    return request;
}

/// The request key's value: "off" -> -1 (exact), a whole number in [0, 64) -> that cap, anything else -> kEcapRequestNone (the key is ignored).
inline int verify_ecap_request_parse(const char* v) {
    if (v == nullptr) return kEcapRequestNone;
    if (v[0] == 'o' && v[1] == 'f' && v[2] == 'f' && v[3] == '\0') return -1;
    const int c = verify_ecap_parse(v);
    return c >= 0 ? c : kEcapRequestNone;
}

/// ECAP v2 (MOD_PLAN section 6 item 1 of the 2026-11-17 queue): STRATA_VERIFY_ECAP_ROWS=c1,c2,... gives the cap per draft
/// row by its window row index: c1 is window row 1 (the first draft), c2 row 2, and the last value repeats for the rows
/// after the list.  Each value is -1 (that row is uncapped: it reads every expert it names) or 0..63.  The list replaces
/// the scalar STRATA_VERIFY_ECAP for every row; unset, the scalar rule runs exactly as before (the scalar function below is
/// the same code path with no list, and verify_ecap_test.cpp checks that a list of one repeated value equals it).
/// STRATA_VERIFY_ECAP_MINP=<p> adds a confidence gate: a draft row whose MTP draft probability is below p gets cap 0
/// whatever its list value.  A row without a known probability is not gated.
constexpr int kEcapRowsMax = 16;

/// The list's value: 0 unset or empty (off), -2 a bad token (a value outside -1..63, an empty field, more than
/// kEcapRowsMax values), else the number of values stored in out[].
inline int verify_ecap_rows_parse(const char* v, int8_t* out) {
    if (v == nullptr || v[0] == '\0') return 0;
    int n = 0;
    const char* p = v;
    for (;;) {
        char* end = nullptr;
        const long c = std::strtol(p, &end, 10);
        if (end == p || c < -1 || c >= 64 || n >= kEcapRowsMax) return -2;
        out[n++] = (int8_t) c;
        if (*end == '\0') return n;
        if (*end != ',') return -2;
        p = end + 1;
    }
}

/// The cap of window row `wrow` (>= 1): the list's value, the last one repeating; `scalar` when there is no list.
inline int verify_ecap_row_cap(const int8_t* rows, int n_rows, int scalar, int64_t wrow) {
    if (rows == nullptr || n_rows <= 0 || wrow < 1) return scalar;
    return rows[wrow - 1 < n_rows ? wrow - 1 : n_rows - 1];
}

/// STRATA_VERIFY_ECAP_MINP's value: -1 unset or empty (off), -2 not a number in (0, 1], else p.
inline float verify_ecap_minp_parse(const char* v) {
    if (v == nullptr || v[0] == '\0') return -1.0f;
    char* end = nullptr;
    const double p = std::strtod(v, &end);
    if (end == v || *end != '\0' || !(p > 0.0) || p > 1.0) return -2.0f;
    return (float) p;
}

/// The MTP draft probabilities of the next window, published by MtpDrafter (chain_poll, chain_outputs_ready, draft_first)
/// and taken by the Verifier: p[r] is the probability of the draft in window row r + 1.  `n` drafts are known; the
/// verifier uses the board only when n is at least its window's draft count (a chain can be longer than the window it
/// feeds) and clears it after every run, so a lookup-draft window after an unused MTP chain is the one way a stale value
/// could be read (unconfirmed static analysis).  Single-threaded use: the decode loop publishes and runs on one thread.
struct EcapConfBoard {
    float p[8] = {};
    int n = 0;
};
inline EcapConfBoard& ecap_conf_board() {
    static EcapConfBoard b;
    return b;
}
/// True when STRATA_VERIFY_ECAP_MINP names a probability: the drafter publishes only then (unset: no work, no change).
inline bool verify_ecap_minp_enabled() {
    static const bool on = verify_ecap_minp_parse(std::getenv("STRATA_VERIFY_ECAP_MINP")) > 0.0f;
    return on;
}
inline void ecap_conf_publish(const float* probs, int n) {
    EcapConfBoard& b = ecap_conf_board();
    if (probs == nullptr || n <= 0) { b.n = 0; return; }
    if (n > 8) n = 8;
    for (int i = 0; i < n; ++i) b.p[i] = probs[i];
    b.n = n;
}

/// The rule above with per-row caps.  `row_base` is the window row of this call's local row 0 (the call's token group
/// starts there).  rows/n_rows: the list (nullptr: the scalar `cap` for every row).  conf/n_conf/minp: the confidence gate,
/// conf[r] is the probability of window row r + 1 (nullptr or minp <= 0: no gate).  A row cap < 0 reads every missed
/// expert of that row.  The other arguments are the scalar rule's, below.
inline int64_t verify_ecap_drop_rows(const int64_t* first_of, const bool* missed, int64_t n_tok, int64_t k, int64_t first,
                                     int64_t row_base, int cap, const int8_t* rows, int n_rows, const float* conf,
                                     int n_conf, float minp, bool* read, bool* drop) {
    const int64_t n = n_tok * k;
    for (int64_t i = 0; i < n; ++i) {
        read[i] = false;
        drop[i] = false;
    }
    const bool gate = conf != nullptr && minp > 0.0f && n_conf > 0;
    if (k <= 0 || (cap < 0 && !(rows != nullptr && n_rows > 0) && !gate)) return 0;
    if (first < 0) first = 0;
    if (first > n_tok) first = n_tok;
    for (int64_t i = 0; i < first * k; ++i)   // 1. the committed rows read every missed expert
        if (missed[i]) read[first_of[i]] = true;
    for (int64_t t = first; t < n_tok; ++t) {   // 2. each draft row adds at most its cap of experts nobody reads yet
        const int64_t wrow = row_base + t;
        int rc = verify_ecap_row_cap(rows, n_rows, cap, wrow);
        if (gate && wrow >= 1 && wrow - 1 < n_conf && conf[wrow - 1] < minp) rc = 0;
        int added = 0;
        for (int64_t j = 0; j < k; ++j) {
            const int64_t i = t * k + j;
            if (!missed[i] || read[first_of[i]]) continue;
            if (rc < 0 || added < rc) {
                read[first_of[i]] = true;
                ++added;
            }
        }
    }
    int64_t dropped = 0;   // 3. what nobody reads is dropped (a later row may have read an earlier row's extra expert)
    for (int64_t i = 0; i < n; ++i)
        if (missed[i] && !read[first_of[i]]) {
            drop[i] = true;
            ++dropped;
        }
    return dropped;
}

/// The scalar rule: first_of[i]: the first entry of the call that names entry i's expert (first_of[i] == i for that
/// one).  missed[i]: entry i's expert is outside the VRAM tier (the CPU computes it or the GPU reads it over PCIe); every
/// entry of one expert has the same value.  first: the first draft row of the call (1 when it holds the window's row 0,
/// else 0).  read: n_tok * k entries of scratch.  Sets drop[i] for every dropped entry and returns how many; cap < 0
/// drops nothing.
inline int64_t verify_ecap_drop(const int64_t* first_of, const bool* missed, int64_t n_tok, int64_t k, int64_t first,
                                int cap, bool* read, bool* drop) {
    return verify_ecap_drop_rows(first_of, missed, n_tok, k, first, 0, cap, nullptr, 0, nullptr, 0, 0.0f, read, drop);
}

/// STRATA_VERIFY_ECAP_WBUDGET=<b> (Q2_0 program round 2, branch q20-r2; opt-in, LOSSY, default off): the WEIGHT-aware draft-row
/// rule.  Where ECAP caps the COUNT of new CPU experts per draft row, this caps the router-weight SHARE a draft row may lose: a
/// draft row (window rows 1..T-1, never row 0) may lose at most b of its own routing-weight sum to skipped experts.  Experts are
/// dropped in ascending order of the total weight they carry in the draft rows that name them (greedy, one skip zeroes every row
/// of the expert as the pool's tail skip does), an expert is droppable only when it is missed (outside VRAM), no committed row
/// names it, and every draft row naming it still has budget for it.  Same skip semantics as ECAP (zero row, no renormalisation).
/// Why: offline on the real weighted window trace (IQ2_XS routing) at equal CPU-expert savings the skipped weight mass is about
/// 15% lower and the squared mass (a noise-energy proxy) about 28% lower than the count cap; MODEL, one workload, not measured on
/// Q2_0 or on the engine.  Needs the routing weights on the host (the verifier publishes them when this is on).
inline float verify_ecap_wbudget_parse(const char* v) {
    if (v == nullptr || v[0] == '\0') return 0.0f;
    char* end = nullptr;
    const double b = std::strtod(v, &end);
    if (end == v || *end != '\0' || !(b > 0.0) || !(b < 1.0)) return -1.0f;   // -1: a bad value (the caller says so and stays off)
    return (float) b;
}
inline float ecap_wbudget_value() {
    static const float b = verify_ecap_wbudget_parse(std::getenv("STRATA_VERIFY_ECAP_WBUDGET"));
    return b;
}
inline bool ecap_wbudget_on() { return ecap_wbudget_value() > 0.0f; }

/// The rule.  first_of/missed/n_tok/k/first as verify_ecap_drop; w[i] the routing weight of entry i (token * k + j); b in (0,1).
/// drop[] (n_tok * k) is set for every dropped entry; returns the number of dropped entries.  Limits: n_tok <= 32, k <= 64
/// (larger: nothing dropped).  A NaN or negative weight in a draft row, or a draft row with weight sum <= 0, makes that row
/// non-droppable (it keeps every expert).
inline int64_t verify_ecap_wbudget_drop(const int64_t* first_of, const bool* missed, const float* w, int64_t n_tok, int64_t k,
                                        int64_t first, float b, bool* drop) {
    const int64_t n = n_tok * k;
    for (int64_t i = 0; i < n; ++i) drop[i] = false;
    if (!(b > 0.0f) || k <= 0 || k > 64 || n_tok > 32 || w == nullptr) return 0;
    if (first < 0) first = 0;
    if (first >= n_tok) return 0;
    double lim[32], acc[32];
    bool rowok[32];
    for (int64_t t = first; t < n_tok; ++t) {
        double sum = 0.0;
        bool ok = true;
        for (int64_t j = 0; j < k; ++j) {
            const float x = w[t * k + j];
            if (!(x >= 0.0f)) ok = false;
            sum += (double) x;
        }
        rowok[t] = ok && sum > 0.0;
        lim[t] = (double) b * sum * (1.0 + 1e-6);
        acc[t] = 0.0;
    }
    // candidates: the first entry of every missed expert that no committed row names; cost = its weight over the draft rows
    int64_t cand[64 * 32];
    double cost[64 * 32];
    int64_t nc = 0;
    for (int64_t i = first * k; i < n; ++i) {
        if (!missed[i] || first_of[i] != i) continue;   // the expert's first entry of the call
        bool needed = false, bad = false;
        double c = 0.0;
        for (int64_t j = 0; j < n; ++j) {
            if (first_of[j] != i) continue;
            if (j < first * k) needed = true;
            else {
                if (!rowok[j / k]) bad = true;
                c += (double) w[j];
            }
        }
        if (needed || bad) continue;
        cand[nc] = i;
        cost[nc++] = c;
        if (nc >= 64 * 32) break;
    }
    // ascending cost, ties to the later entry (the weaker routing rank)
    for (int64_t a = 1; a < nc; ++a) {
        const int64_t ci = cand[a];
        const double cc = cost[a];
        int64_t p = a - 1;
        while (p >= 0 && (cost[p] > cc || (cost[p] == cc && cand[p] < ci))) {
            cand[p + 1] = cand[p];
            cost[p + 1] = cost[p];
            --p;
        }
        cand[p + 1] = ci;
        cost[p + 1] = cc;
    }
    int64_t dropped = 0;
    for (int64_t a = 0; a < nc; ++a) {
        const int64_t e0 = cand[a];
        double add[32] = {};
        for (int64_t j = 0; j < n; ++j)
            if (first_of[j] == e0) add[j / k] += (double) w[j];
        bool fits = true;
        for (int64_t t = first; t < n_tok; ++t)
            if (add[t] > 0.0 && acc[t] + add[t] > lim[t]) { fits = false; break; }
        if (!fits) continue;
        for (int64_t t = first; t < n_tok; ++t) acc[t] += add[t];
        for (int64_t j = 0; j < n; ++j)
            if (first_of[j] == e0) { drop[j] = true; ++dropped; }
    }
    return dropped;
}

}  // namespace strata::core
