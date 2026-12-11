// include/strata/kernels/head_bound_prune_rule.hpp - the decision rule and the host-checkable pieces of STRATA_HEAD_BOUND_PRUNE.
//
// STRATA_HEAD_BOUND_PRUNE (LEADS.md, lead "two-stage verify head with a norm bound") is the HIP / gfx1100 port of the exact residual-norm head that
// upstream has for sm_80+ as vhead_bitplane.  This header holds the parts that are plain C++ (no GPU): they are shared by the device kernels
// (head_bound_prune.cu) and by the host test (src/kernels/head_bound_prune_rule_test.cpp), so the test checks the very functions the kernels run.
//
// THE RULE (exact, no approximation of the result).  A row v of the head has the exact logit L_v = w_v . x  (w_v the Q6_K row, x the q8_1-quantised
// activation as the head's GEMV sees it).  A 4-bit PLANE copy of the row (one fp16 scale d32 and 16 levels per 32 weights) gives the approximate
// logit a_v = w'_v . x, and the residual e_v = w_v - w'_v has a norm rho[v][g] per 256-weight group g that was computed in float64 when the plane was
// built.  Cauchy-Schwarz per group:
//
//     |L_v - a_v|  <=  s_v = sum_g rho[v][g] * xn[g]          (xn[g] = || x over group g ||, inflated by kNormSafety)
//
// The float rounding of the two dots (the plane's and the head's own) is bounded by 2^-15 * (WN_v * XN + s_v), WN_v = ||w'_v||, XN = ||x||: the
// absolute sum of the terms of either dot is at most WN_v * XN + s_v (Cauchy-Schwarz again), and 18 float operations on it are 1.1e-6 of that, so
// kRelEps = 2^-15 has a 28 times margin.  So with m_v = kRelEps * (WN_v * XN + s_v):
//
//     lowb_v = a_v - s_v - m_v  <=  Ltilde_v  <=  up_v = a_v + s_v + m_v        (Ltilde_v = the float logit the head's kernel writes)
//
// lo = max( max_u lowb_u , Ltilde_seed )  is a lower bound of the largest logit, because every term of the max is below some Ltilde.  A row with
// up_v < lo (strict) has Ltilde_v < the largest logit, so it is neither the argmax nor tied with it: it is pruned.  Every row that survives
// (survives(up, lo) = !(up < lo), which keeps NaN) is evaluated with the head's OWN arithmetic (the same expression order as rdna_q6k_kernel), and
// the winner is the largest value, the lowest row on a tie, a NaN or -inf never winning: argmax_rows' rule.  The result is the unpruned head's.
#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_HBP_HD __host__ __device__
#else
#define STRATA_HBP_HD
#endif

namespace strata::kernels::hbp {

constexpr float kRelEps = 1.0f / 32768.0f;   // 2^-15, see above
constexpr float kNormSafety = 1.0001f;       // on every norm (float64 -> float -> fp16 round-up, and the activation's float sums)
constexpr int kSbElems = 256;                // one Q6_K superblock = one rho / xn group
constexpr int kQ6kBytes = 210;

STRATA_HBP_HD inline float bits_f(uint32_t u) { return __builtin_bit_cast(float, u); }
STRATA_HBP_HD inline uint32_t f_bits(float f) { return __builtin_bit_cast(uint32_t, f); }
STRATA_HBP_HD inline bool finite(float f) { return (f_bits(f) & 0x7f800000u) != 0x7f800000u; }
STRATA_HBP_HD inline float neg_inf() { return bits_f(0xff800000u); }
STRATA_HBP_HD inline float pos_inf() { return bits_f(0x7f800000u); }

// fp16 <-> float without any library (the same bits on the host and in the kernels)
STRATA_HBP_HD inline float half_to_float(uint16_t h) {
    const uint32_t s = ((uint32_t) h & 0x8000u) << 16;
    const uint32_t e = ((uint32_t) h >> 10) & 0x1fu;
    const uint32_t m = (uint32_t) h & 0x3ffu;
    if (e == 0) {
        const float v = (float) m * 5.9604644775390625e-8f;   // m * 2^-24
        return s ? -v : v;
    }
    if (e == 31) return bits_f(s | 0x7f800000u | (m << 13));
    return bits_f(s | ((e + 112u) << 23) | (m << 13));
}

STRATA_HBP_HD inline uint16_t float_to_half_rn(float f) {
    const uint32_t x = f_bits(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t ax = x & 0x7fffffffu;
    if (ax >= 0x7f800000u) return (uint16_t) (sign | 0x7c00u | (ax > 0x7f800000u ? 0x200u : 0u));
    if (ax >= 0x477ff000u) return (uint16_t) (sign | 0x7c00u);      // >= 65520 rounds to infinity
    if (ax <= 0x33000000u) return (uint16_t) sign;                  // <= 2^-25 rounds to zero (ties to even)
    if (ax < 0x38800000u) {                                         // a subnormal half
        const uint32_t e = ax >> 23;
        const uint32_t m24 = (ax & 0x7fffffu) | 0x800000u;
        const uint32_t shift = 126u - e;                            // 14 .. 24
        uint32_t r = m24 >> shift;
        const uint32_t rem = m24 & ((1u << shift) - 1u);
        const uint32_t hw = 1u << (shift - 1u);
        if (rem > hw || (rem == hw && (r & 1u))) ++r;
        return (uint16_t) (sign | r);
    }
    const uint32_t m = ax - 0x38000000u;                            // rebias the exponent, keep 13 extra mantissa bits
    uint32_t r = m >> 13;
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
    return (uint16_t) (sign | r);
}

// the smallest fp16 that is >= v (v > 0), +inf past 65504; 0 for v == 0; +inf for NaN (a bound that cannot be trusted keeps every row)
STRATA_HBP_HD inline uint16_t float_to_half_up(float v) {
    if (!(v == v)) return 0x7c00u;
    if (!(v > 0.0f)) return 0u;
    if (v > 65504.0f) return 0x7c00u;
    uint16_t h = float_to_half_rn(v);
    if (half_to_float(h) < v) ++h;
    return h;
}

// ---- the plane of a 32-weight block ----
// w[32]: the block's exact weights (floats).  q[32]: the 4-bit levels in [-8, 7].  Returns the fp16 bits of the block scale d32 (round to nearest).
// resid_sq += sum (w - d32*q)^2 and plane_sq += sum (d32*q)^2, both in float64: the plane's residual is measured, never assumed.
STRATA_HBP_HD inline uint16_t quantize_block32(const float* w, int8_t* q, double& resid_sq, double& plane_sq) {
    float mn = 0.0f, mx = 0.0f;
    for (int k = 0; k < 32; ++k) {
        mn = w[k] < mn ? w[k] : mn;
        mx = w[k] > mx ? w[k] : mx;
    }
    const float a = -mn / 8.0f, b = mx / 7.0f;
    const uint16_t hb = float_to_half_rn(a > b ? a : b);
    const float dq = half_to_float(hb);
    const float inv = dq > 0.0f ? 1.0f / dq : 0.0f;
    for (int k = 0; k < 32; ++k) {
        int qi = 0;
        if (dq > 0.0f) {
            float r = w[k] * inv;
            r = r < -8.0f ? -8.0f : (r > 7.0f ? 7.0f : r);
            qi = (int) (r + 8.5f) - 8;                               // round half up inside [-8, 7]
            qi = qi < -8 ? -8 : (qi > 7 ? 7 : qi);
        }
        q[k] = (int8_t) qi;
        const double pv = (double) dq * (double) qi;
        const double e = (double) w[k] - pv;
        resid_sq += e * e;
        plane_sq += pv * pv;
    }
    return hb;
}

// ---- Q6_K ----
// the 32 exact weights of 32-block g32 (0..7) of the 210-byte superblock sbp, as the head's GEMV sees them: float(d * sc) * q, exact in float
// (11 + 7 + 6 bits).  Elements 0..15 are the 16-weight scale group 2*g32, elements 16..31 the group 2*g32 + 1.
STRATA_HBP_HD inline void q6k_block32(const uint8_t* sbp, int g32, float* w) {
    const float d = half_to_float((uint16_t) ((uint32_t) sbp[208] | ((uint32_t) sbp[209] << 8)));
    for (int half = 0; half < 2; ++half) {
        const int sub = 2 * g32 + half;
        const int n = sub >> 3, rem = sub & 7, qid = rem >> 1;
        const float ds = d * (float) (int) (int8_t) sbp[192 + sub];
        const uint8_t* ql = sbp + 64 * n;
        const uint8_t* qh = sbp + 128 + 32 * n;
        for (int j = 0; j < 16; ++j) {
            const int l = (rem & 1) * 16 + j;
            const uint32_t lo4 = qid == 0 ? (ql[l] & 0x0fu) : qid == 1 ? (ql[l + 32] & 0x0fu) : qid == 2 ? (uint32_t) (ql[l] >> 4) : (uint32_t) (ql[l + 32] >> 4);
            const uint32_t hi2 = (qh[l] >> (2 * qid)) & 3u;
            w[half * 16 + j] = ds * (float) ((int) (lo4 | (hi2 << 4)) - 32);
        }
    }
}

// ---- keys: an order-preserving map of a float, and the (value, lowest row) key of the winner ----
STRATA_HBP_HD inline int32_t f2o(float f) {
    const int32_t i = (int32_t) f_bits(f);
    return i >= 0 ? i : (i ^ 0x7fffffff);
}
STRATA_HBP_HD inline float o2f(int32_t o) {
    const int32_t i = o >= 0 ? o : (o ^ 0x7fffffff);
    return bits_f((uint32_t) i);
}
// can this value win?  argmax_rows takes `s > -inf` only: NaN and -inf never win
STRATA_HBP_HD inline bool can_win(float v) { return v > neg_inf(); }
// larger key = larger value, then LOWER row; -0 is +0.  Never 0 for a winnable value (0 means "no winner").
STRATA_HBP_HD inline uint64_t pack_key(float v, uint32_t row) {
    if (v == 0.0f) v = 0.0f;
    const uint32_t u = (uint32_t) f2o(v) ^ 0x80000000u;
    return ((uint64_t) u << 32) | (uint64_t) (0xffffffffu - row);
}
STRATA_HBP_HD inline uint32_t key_row(uint64_t k) { return 0xffffffffu - (uint32_t) (k & 0xffffffffu); }
STRATA_HBP_HD inline float key_value(uint64_t k) { return o2f((int32_t) ((uint32_t) (k >> 32) ^ 0x80000000u)); }

// ---- the bounds ----
// a: the plane's logit, wnxn: WN_v * XN, s: the slack.  A bound that is not finite keeps the row (survives() is true for NaN) and never raises lo.
STRATA_HBP_HD inline void bounds(float a, float wnxn, float s, float& lowb, float& upb) {
    const float m = kRelEps * (wnxn + s);
    lowb = a - s - m;
    upb = a + s + m;
}
STRATA_HBP_HD inline bool survives(float up, float lo) { return !(up < lo); }

}  // namespace strata::kernels::hbp
