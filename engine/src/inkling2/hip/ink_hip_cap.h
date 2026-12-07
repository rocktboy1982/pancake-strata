// engine/src/inkling2/hip/ink_hip_cap.h
// Pure host/device logic of the ink-cap switches (no HIP calls, no globals): host unit test tests/core/ink_hip_cap_test.cpp.
//
//   STRATA_INK_GQA_SHARED=1      (default off, NOT bit-exact: reduction order)  one K/V read for the 3 query heads of a GQA group (and, in a verify window,
//                                for up to 4 rows): split-KV decode / tree-verify attention of the GLOBAL visits.
//   STRATA_INK_GQA_SPLITS=N      max KV splits of that kernel (4..32, default 16);  STRATA_INK_GQA_CHUNK=T  tokens per split (64..8192, default 256).
//   STRATA_INK_KV_INT8=1         (LOSSY, default off)  the FP8-layout KV pool holds int8 + one float scale per token and per K / V instead of e4m3.
//   STRATA_INK_DF2_KV_COST=x     (default off; changes only the window size)  long-context term of the DFlash 2 window cost model (the shipped model has none).
//
// No code of any fork is used.  Papers the ideas come from: MoE-Spec arXiv 2602.16052 (per-layer expert budget in the verify window, lossy), EVICT arXiv 2605.00342
// (draft-tree truncation by a profiled verify cost, lossless), flash decoding (split-KV with a log-sum-exp merge).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace strata::inkling2::cap {

// ---- model constants (read from the code: config.json values in inkling2_loop / ink_hip_backend, pack sizes in terminal/strata_control/inkling_fit.py) ----
inline constexpr int kExperts = 128;        // routed experts per layer, no shared expert
inline constexpr int kTopK = 8;
inline constexpr int kVisits = 48;          // 24 stored layers, the 12 core layers run 3 times
inline constexpr int kGlobalVisits = 8;     // global layers 5, 11, 17, 23; 11 and 17 are in the loop
inline constexpr int kMaxRows = 16;         // kTreeMaxM

// "1" switches a flag on; unset, empty, or anything else leaves it off.
inline bool flag_on(const char* v) noexcept { return v != nullptr && v[0] == '1' && v[1] == '\0'; }

// A whole non-negative number in [lo, hi]; anything else (unset, empty, text, sign, out of range) returns def.
inline int parse_range(const char* v, int lo, int hi, int def) noexcept {
    if (v == nullptr || v[0] == '\0') return def;
    long n = 0;
    for (const char* p = v; *p; ++p) {
        if (*p < '0' || *p > '9' || n > 1000000) return def;
        n = n * 10 + (*p - '0');
    }
    return (n >= lo && n <= hi) ? static_cast<int>(n) : def;
}

// ---- split-KV geometry shared by the kernels and the tests ---------------------------------------------------------------------------------------------
inline constexpr int kGqaSplitsDefault = 16;
inline constexpr int kGqaChunkDefault = 256;

// Splits a row group uses for a prefix of `len` keys: ceil(len / chunk) clamped to 1..n_cfg (a function of the prefix length only, so the device decides it
// per step inside a captured graph).
constexpr int gqa_n_eff(int len, int n_cfg, int chunk) noexcept {
    const int n = (len + chunk - 1) / chunk;
    return n < 1 ? 1 : (n > n_cfg ? n_cfg : n);
}

// Keys per split: ceil(len / n_eff) rounded up to a whole 64-token KV page.
constexpr int gqa_split_chunk(int len, int n_eff) noexcept {
    const int c = (len + n_eff - 1) / n_eff;
    return (c + 63) / 64 * 64;
}

struct KeyRange { int beg; int end; };
constexpr KeyRange gqa_split_range(int len, int n_eff, int sp) noexcept {
    const int c = gqa_split_chunk(len, n_eff);
    const int beg = sp * c;
    const int e = beg + c;
    return KeyRange{beg < len ? beg : len, e < len ? e : len};
}

// ---- STRATA_INK_KV_INT8: reference quantiser (the device kernel does the same arithmetic) -----------------------------------------------------------
// One scale per token and per K / V: scale = max|x| / 127 over the token's n_kv * head_dim values (1.0 when max|x| <= 1e-12), q = clamp(rint(x / scale), -127, 127),
// x' = q * scale.  The scale lives in the existing per-token float array of the FP8 layout (k_scales / v_scales), the codes in the 1-byte pool.
inline float kv_int8_scale(const float* x, int n) noexcept {
    float mx = 0.0f;
    for (int i = 0; i < n; ++i) { const float a = std::fabs(x[i]); if (a > mx) mx = a; }
    return (mx > 1e-12f) ? mx * (1.0f / 127.0f) : 1.0f;
}
inline int8_t kv_int8_code(float x, float inv_scale) noexcept {
    float q = std::nearbyint(x * inv_scale);
    if (q > 127.0f) q = 127.0f;
    if (q < -127.0f) q = -127.0f;
    return static_cast<int8_t>(q);
}

// ---- STRATA_INK_DF2_KV_COST: long-context term of the window cost model --------------------------------------------------------------------------------
// The shipped model (ink_hip_backend df2_draft): rate(mb) = E[tokens](mb) / (1 + ratio * (1 - (15/16)^mb)), cost in units of one plain step; it has no term for
// the verify attention, which on the generic gfx1100 path (k3_flash_swa_gqa_tree, grid (n_head, rows), no key split) walks the whole committed prefix once PER
// ROW.  The added term, in plain-step units: kvc * (pos / 32768) * (1 + slope * (mb - 1)), where kvc is what reading the 32K-deep global KV once costs
// relative to a plain step (the third-party SQ-10 curve gives about 6.4 ms of 11.8 ms = 0.54 per 32K; a parameter to be fitted on the box, not a measurement
// of ours) and slope = 1 when every row re-reads the prefix (shipped tree kernel), smaller with STRATA_INK_GQA_SHARED=1 (kSharedRowSlope: a guess).
inline constexpr double kSharedRowSlope = 0.25;
inline double kv_cost_parse(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return 0.0;
    char* end = nullptr;
    const double x = std::strtod(v, &end);
    if (end == v || *end != '\0' || !(x > 0.0) || x > 100.0) return 0.0;
    return x;
}
inline double kv_cost_term(int mb, int pos, double kvc, bool shared) noexcept {
    if (kvc <= 0.0 || mb < 1 || pos <= 0) return 0.0;
    const double slope = shared ? kSharedRowSlope : 1.0;
    return kvc * (static_cast<double>(pos) / 32768.0) * (1.0 + slope * (mb - 1));
}

// The window size the (extended) model picks: mb in [mb_lo, want] maximising pref_p[mb - 1] / (1 + ratio * (1 - (15/16)^mb) + kv term).  Same loop as df2_draft.
inline int pick_window(const double* pref_p, int want, int mb_lo, double ratio, double plain_mul, int pos, double kvc, bool shared) noexcept {
    int best = want < 3 ? want : 3;
    double best_rate = -1.0;
    for (int mb = 1; mb <= want; ++mb) {
        if (mb < mb_lo && plain_mul <= 0.0) continue;
        const double e_tok = pref_p[mb - 1];
        const double exp_frac = 1.0 - std::pow(15.0 / 16.0, static_cast<double>(mb));
        double rate = e_tok / (1.0 + ratio * exp_frac + kv_cost_term(mb, pos, kvc, shared));
        if (mb < mb_lo) rate *= plain_mul;
        if (rate > best_rate) { best_rate = rate; best = mb; }
    }
    return best;
}

}  // namespace strata::inkling2::cap
