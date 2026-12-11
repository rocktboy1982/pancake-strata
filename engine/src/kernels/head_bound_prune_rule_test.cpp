// src/kernels/head_bound_prune_rule_test.cpp - host test (no GPU) of STRATA_HEAD_BOUND_PRUNE's rule: the very functions the kernels run
// (include/strata/kernels/head_bound_prune_rule.hpp), driven against a float emulation of the two stages on random and adversarial heads.
//
//   1  fp16 conversions: every half bit pattern round-trips, round-to-nearest and round-up are what they say
//   2  keys: the ordered map is monotone, the (value, lowest row) key orders as argmax_rows does, -0 = +0, NaN / -inf cannot win
//   3  q6k_block32 = an independent ggml-style Q6_K dequantiser (random superblocks)
//   4  quantize_block32: levels in [-8, 7], the reported residual is the measured one
//   5  the rule: for random heads (random Q6_K bytes, the activation quantised to q8_1 as the engine does) the float logit of the head's own lane
//      structure lies inside [a - s - m, a + s + m] for EVERY row, in many scenarios (outliers, tiny and huge scales, orthogonal-ish x), and the
//      survivors' best (value, lowest row) is the brute-force argmax, ties included; planted extremes (row 0, last row), equal rows, all rows
//      equal, x = 0
// Exit 0 pass, 1 fail.  Plain C++17, no dependencies.
#include "strata/kernels/head_bound_prune_rule.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace hbp = strata::kernels::hbp;

namespace {
int g_fail = 0;
#define CHECK(cond, ...)                                                    \
    do {                                                                    \
        if (!(cond)) {                                                      \
            ++g_fail;                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); \
            std::fprintf(stderr, __VA_ARGS__);                              \
            std::fprintf(stderr, "\n");                                     \
        }                                                                   \
    } while (0)

// ---------------- 1 ----------------
void test_half() {
    for (uint32_t h = 0; h < 0x10000u; ++h) {
        const uint32_t e = (h >> 10) & 31u;
        if (e == 31u) continue;
        const float f = hbp::half_to_float((uint16_t) h);
        const uint16_t back = hbp::float_to_half_rn(f);
        CHECK(back == (uint16_t) h || (f == 0.0f && (back & 0x7fffu) == 0), "roundtrip %04x -> %g -> %04x", h, f, back);
    }
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (int i = 0; i < 200000; ++i) {
        const int ex = (int) (rng() % 40) - 28;
        const float v = std::ldexp(u(rng), ex);
        const uint16_t h = hbp::float_to_half_rn(v);
        const double hv = hbp::half_to_float(h);
        // nearest: no other half is closer
        const uint16_t hn = (uint16_t) (h + 1), hp = (uint16_t) (h - 1);
        const double dh = std::fabs(hv - (double) v);
        if (std::fabs(v) < 60000.0f) {
            if ((h & 0x7fffu) != 0x7bffu) CHECK(std::fabs((double) hbp::half_to_float(hn) - (double) v) >= dh * 0.999999 || (h >> 15) != (hn >> 15), "rn not nearest (up) v=%g", v);
            if ((h & 0x7fffu) != 0) CHECK(std::fabs((double) hbp::half_to_float(hp) - (double) v) >= dh * 0.999999 || (h >> 15) != (hp >> 15), "rn not nearest (dn) v=%g", v);
        }
        const float av = std::fabs(v);
        const uint16_t up = hbp::float_to_half_up(av);
        if (av > 0.0f && av <= 65504.0f) {
            CHECK(hbp::half_to_float(up) >= av, "up below v=%g", av);
            if (up > 0) CHECK(hbp::half_to_float((uint16_t) (up - 1)) < av, "up not minimal v=%g", av);
        }
    }
    CHECK(hbp::float_to_half_up(0.0f) == 0, "up(0)");
    CHECK(hbp::float_to_half_up(1e9f) == 0x7c00u, "up(1e9) = inf");
    CHECK(hbp::float_to_half_up(std::nanf("")) == 0x7c00u, "up(nan) = inf");
    CHECK(hbp::float_to_half_rn(65519.0f) == 0x7bffu && hbp::float_to_half_rn(65520.0f) == 0x7c00u, "rn at the top");
    CHECK(hbp::float_to_half_rn(std::ldexp(1.0f, -25)) == 0 && hbp::float_to_half_rn(std::ldexp(1.0f, -24)) == 1, "rn at the bottom");
}

// ---------------- 2 ----------------
void test_keys() {
    std::mt19937 rng(12);
    std::vector<float> v;
    for (int i = 0; i < 4000; ++i) {
        uint32_t b = (uint32_t) rng();
        if ((b & 0x7f800000u) == 0x7f800000u) continue;   // finite only
        v.push_back(hbp::bits_f(b));
    }
    v.push_back(0.0f);
    v.push_back(-0.0f);
    std::sort(v.begin(), v.end());
    for (size_t i = 1; i < v.size(); ++i)
        if (!(v[i - 1] == 0.0f && v[i] == 0.0f)) CHECK(hbp::f2o(v[i - 1]) <= hbp::f2o(v[i]), "f2o monotone %g %g", v[i - 1], v[i]);   // (+0 and -0 are one key: pack_key)
    for (float f : v) CHECK(hbp::o2f(hbp::f2o(f)) == f || (f == 0.0f), "o2f(f2o) %g", f);
    CHECK(hbp::pack_key(-0.0f, 7) == hbp::pack_key(0.0f, 7), "-0 is +0");
    CHECK(hbp::pack_key(2.0f, 9) > hbp::pack_key(1.0f, 0), "larger value wins");
    CHECK(hbp::pack_key(1.0f, 3) > hbp::pack_key(1.0f, 4), "lower row wins a tie");
    CHECK(hbp::pack_key(1.0f, 0) > hbp::pack_key(-1.0f, 0), "sign");
    CHECK(hbp::pack_key(hbp::pos_inf(), 5) > hbp::pack_key(3.4e38f, 0), "+inf wins");
    for (int i = 0; i < 1000; ++i) {
        const float f = v[rng() % v.size()];
        const uint32_t row = (uint32_t) rng() % 300000u;
        const uint64_t k = hbp::pack_key(f, row);
        CHECK(k != 0, "key is never 0");
        CHECK(hbp::key_row(k) == row, "key_row");
        CHECK(hbp::key_value(k) == f || f == 0.0f, "key_value %g", f);
    }
    CHECK(!hbp::can_win(std::nanf("")) && !hbp::can_win(hbp::neg_inf()) && hbp::can_win(-1e30f) && hbp::can_win(hbp::pos_inf()), "can_win");
    CHECK(hbp::survives(std::nanf(""), 1.0f) && hbp::survives(1.0f, 1.0f) && !hbp::survives(0.99f, 1.0f) && hbp::survives(1.0f, hbp::neg_inf()),
          "survives: the tie rule is '<', NaN is kept");
}

// ---------------- 3 ----------------
// ggml's dequantize_row_q6_K, loop for loop (the reference), integers only: the 256 levels of a superblock and their scale index
void ref_q6k(const uint8_t* x, int* q, int* sc_idx) {
    const uint8_t* ql = x;
    const uint8_t* qh = x + 128;
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            q[n + l + 0] = (int) ((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            q[n + l + 32] = (int) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            q[n + l + 64] = (int) ((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            q[n + l + 96] = (int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            sc_idx[n + l + 0] = (n / 128) * 8 + is + 0;
            sc_idx[n + l + 32] = (n / 128) * 8 + is + 2;
            sc_idx[n + l + 64] = (n / 128) * 8 + is + 4;
            sc_idx[n + l + 96] = (n / 128) * 8 + is + 6;
        }
        ql += 64;
        qh += 32;
    }
}

void random_sb(std::mt19937& rng, uint8_t* b, float dmin, float dmax) {
    for (int j = 0; j < 192; ++j) b[j] = (uint8_t) rng();
    for (int s = 0; s < 16; ++s) b[192 + s] = (uint8_t) (int8_t) ((int) (rng() % 127) - 63);
    std::uniform_real_distribution<float> u(dmin, dmax);
    const uint16_t d = hbp::float_to_half_rn(u(rng));
    b[208] = (uint8_t) (d & 0xff);
    b[209] = (uint8_t) (d >> 8);
}

void test_q6k_decode() {
    std::mt19937 rng(13);
    for (int t = 0; t < 400; ++t) {
        uint8_t sb[210];
        random_sb(rng, sb, 0.001f, 0.05f);
        int q[256], si[256];
        ref_q6k(sb, q, si);
        const float d = hbp::half_to_float((uint16_t) (sb[208] | (sb[209] << 8)));
        for (int g = 0; g < 8; ++g) {
            float w[32];
            hbp::q6k_block32(sb, g, w);
            for (int k = 0; k < 32; ++k) {
                const int e = g * 32 + k;
                const float ref = (d * (float) (int) (int8_t) sb[192 + si[e]]) * (float) q[e];
                CHECK(w[k] == ref, "q6k_block32 g=%d k=%d: %g vs %g", g, k, w[k], ref);
                // and the exactness claim: the product float(d*sc) * q is exact
                const double ex = (double) d * (double) (int) (int8_t) sb[192 + si[e]] * (double) q[e];
                CHECK((double) w[k] == ex, "q6k weight not exact in float");
            }
        }
    }
}

// ---------------- 4 ----------------
void test_quantize_block() {
    std::mt19937 rng(14);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int t = 0; t < 2000; ++t) {
        float w[32];
        const float sc = std::ldexp(1.0f, (int) (rng() % 30) - 20);
        for (float& v : w) v = nd(rng) * sc;
        if (t % 7 == 0) std::fill(w, w + 32, 0.0f);
        if (t % 11 == 0) w[rng() % 32] *= 100.0f;
        int8_t q[32];
        double r = 0, p = 0;
        const uint16_t hb = hbp::quantize_block32(w, q, r, p);
        const double d = hbp::half_to_float(hb);
        double r2 = 0, p2 = 0;
        for (int k = 0; k < 32; ++k) {
            CHECK(q[k] >= -8 && q[k] <= 7, "level range");
            const double e = (double) w[k] - d * (double) q[k];
            r2 += e * e;
            p2 += d * q[k] * d * q[k];
        }
        CHECK(std::fabs(r - r2) <= 1e-12 * (r2 + 1e-300) && std::fabs(p - p2) <= 1e-12 * (p2 + 1e-300), "residual %g vs %g", r, r2);
        // the plane is a real approximation when the scale is representable
        double wsq = 0;
        for (float v : w) wsq += (double) v * v;
        if (d > 0 && t % 7 != 0 && sc > 1e-3f) CHECK(r <= wsq, "residual %g above the block's own energy %g", r, wsq);
    }
}

// ---------------- 5 ----------------
struct Head {
    int n_in, n_out, nsb, nb32;
    std::vector<uint8_t> w;                 // n_out rows of nsb superblocks
    std::vector<int8_t> q4;                 // [n_out][n_in] plane levels
    std::vector<uint16_t> d32;              // [n_out][nb32]
    std::vector<uint16_t> rho;              // [n_out][nsb]
    std::vector<uint16_t> wn;               // [n_out]
};

Head build(std::mt19937& rng, int n_in, int n_out, float dmin, float dmax) {
    Head h;
    h.n_in = n_in;
    h.n_out = n_out;
    h.nsb = n_in / 256;
    h.nb32 = n_in / 32;
    h.w.resize((size_t) n_out * h.nsb * 210);
    for (int r = 0; r < n_out; ++r)
        for (int sb = 0; sb < h.nsb; ++sb) random_sb(rng, &h.w[((size_t) r * h.nsb + sb) * 210], dmin, dmax);
    return h;
}

void plane(Head& h) {
    h.q4.assign((size_t) h.n_out * h.n_in, 0);
    h.d32.assign((size_t) h.n_out * h.nb32, 0);
    h.rho.assign((size_t) h.n_out * h.nsb, 0);
    h.wn.assign((size_t) h.n_out, 0);
    for (int r = 0; r < h.n_out; ++r) {
        double plane_sq = 0;
        for (int sb = 0; sb < h.nsb; ++sb) {
            double resid = 0;
            for (int g = 0; g < 8; ++g) {
                float wv[32];
                hbp::q6k_block32(&h.w[((size_t) r * h.nsb + sb) * 210], g, wv);
                h.d32[(size_t) r * h.nb32 + sb * 8 + g] = hbp::quantize_block32(wv, &h.q4[(size_t) r * h.n_in + sb * 256 + g * 32], resid, plane_sq);
            }
            h.rho[(size_t) r * h.nsb + sb] = hbp::float_to_half_up((float) std::sqrt(resid) * hbp::kNormSafety);
        }
        h.wn[r] = hbp::float_to_half_up((float) std::sqrt(plane_sq) * hbp::kNormSafety);
    }
}

struct Act {
    std::vector<int8_t> q;   // n_in
    std::vector<float> d8;   // nb32 (fp16-rounded)
    std::vector<float> xn;   // per superblock
    float xn_tot;
};

// the engine's q8_1: d = amax / 127 (an fp16), q = round(x / d)
Act quantize_act(const std::vector<float>& x) {
    Act a;
    const int n = (int) x.size(), nb = n / 32;
    a.q.resize(n);
    a.d8.resize(nb);
    for (int b = 0; b < nb; ++b) {
        float amax = 0;
        for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(x[b * 32 + k]));
        const uint16_t hb = hbp::float_to_half_rn(amax / 127.0f);
        const float d = hbp::half_to_float(hb);
        a.d8[b] = d;
        for (int k = 0; k < 32; ++k) a.q[b * 32 + k] = (int8_t) (d > 0 ? std::max(-127, std::min(127, (int) std::lrintf(x[b * 32 + k] / d))) : 0);
    }
    const int nsb = n / 256;
    a.xn.resize(nsb);
    float t = 0;
    for (int sb = 0; sb < nsb; ++sb) {
        float acc = 0;
        for (int b = 0; b < 8; ++b) {
            int ss = 0;
            for (int k = 0; k < 32; ++k) ss += (int) a.q[(sb * 8 + b) * 32 + k] * (int) a.q[(sb * 8 + b) * 32 + k];
            acc += (a.d8[sb * 8 + b] * a.d8[sb * 8 + b]) * (float) ss;
        }
        a.xn[sb] = std::sqrt(acc) * hbp::kNormSafety;
        t += a.xn[sb] * a.xn[sb];
    }
    a.xn_tot = std::sqrt(t) * hbp::kNormSafety;
    return a;
}

float lane_tree(float* v) {   // 32 lanes, pairwise tree (the kernels' DPP order differs; any order obeys the same bound)
    for (int off = 1; off < 32; off <<= 1)
        for (int i = 0; i + off < 32; i += 2 * off) v[i] += v[i + off];
    return v[0];
}

// the head's own Q6_K lane structure (rdna_q6k_kernel): a lane takes 8 weights of one 32-block a superblock
float exact_logit(const Head& h, int row, const Act& a) {
    float acc[32] = {0};
    for (int sb = 0; sb < h.nsb; ++sb) {
        const uint8_t* b = &h.w[((size_t) row * h.nsb + sb) * 210];
        int q[256], si[256];
        ref_q6k(b, q, si);
        const float d = hbp::half_to_float((uint16_t) (b[208] | (b[209] << 8)));
        for (int lane = 0; lane < 32; ++lane) {
            const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
            const int sc = (int) (int8_t) b[192 + n * 8 + (l >> 4) + 2 * qd];
            const int e0 = n * 128 + qd * 32 + l;
            int s = 0;
            for (int k = 0; k < 8; ++k) s += q[e0 + k] * (int) a.q[sb * 256 + e0 + k];
            const float ds = d * (float) sc;
            acc[lane] = std::fmaf(ds * a.d8[sb * 8 + n * 4 + qd], (float) s, acc[lane]);
        }
    }
    return lane_tree(acc);
}

void stage1(const Head& h, int row, const Act& a, float& approx, float& lowb, float& upb) {
    float acc[32] = {0};
    for (int sb = 0; sb < h.nsb; ++sb)
        for (int lane = 0; lane < 32; ++lane) {
            const int blk = lane >> 2, part = lane & 3;
            const float d = hbp::half_to_float(h.d32[(size_t) row * h.nb32 + sb * 8 + blk]);
            int s = 0;
            for (int k = 0; k < 8; ++k) s += (int) h.q4[(size_t) row * h.n_in + sb * 256 + blk * 32 + part * 8 + k] * (int) a.q[sb * 256 + blk * 32 + part * 8 + k];
            acc[lane] = std::fmaf(d * a.d8[sb * 8 + blk], (float) s, acc[lane]);
        }
    approx = lane_tree(acc);
    float sl = 0;
    for (int sb = 0; sb < h.nsb; ++sb) sl += hbp::half_to_float(h.rho[(size_t) row * h.nsb + sb]) * a.xn[sb];
    hbp::bounds(approx, hbp::half_to_float(h.wn[row]) * a.xn_tot, sl, lowb, upb);
}

struct Run {
    int survivors = 0, survivors_pre = 0, viol = 0, wrong = 0;
};

// the whole pipeline on the host: bounds for every row, lo = max(lowb, seed's exact), survivors, best key; against the brute force
Run pipeline(const Head& h, const Act& a, const char* what, std::vector<float>* exact_out = nullptr) {
    const int n = h.n_out;
    std::vector<float> ap(n), lb(n), ub(n), ex(n);
    float lo = hbp::neg_inf();
    unsigned long long seed = 0;
    for (int r = 0; r < n; ++r) {
        stage1(h, r, a, ap[r], lb[r], ub[r]);
        ex[r] = exact_logit(h, r, a);
        if (hbp::finite(lb[r]) && hbp::finite(ub[r])) {
            lo = std::max(lo, lb[r]);
            seed = std::max<unsigned long long>(seed, hbp::pack_key(ap[r], (uint32_t) r));
        }
    }
    Run run;
    for (int r = 0; r < n; ++r) {
        if (hbp::survives(ub[r], lo)) ++run.survivors_pre;
        if (!(lb[r] <= ex[r] && ex[r] <= ub[r])) {
            ++run.viol;
            if (run.viol < 4) std::fprintf(stderr, "  [%s] row %d: exact %.9g outside [%.9g, %.9g] (approx %.9g)\n", what, r, ex[r], lb[r], ub[r], ap[r]);
        }
    }
    if (seed != 0) {
        const float Ls = ex[hbp::key_row(seed)];
        if (hbp::finite(Ls)) lo = std::max(lo, Ls);
    }
    unsigned long long best = 0;
    for (int r = 0; r < n; ++r)
        if (hbp::survives(ub[r], lo)) {
            ++run.survivors;
            if (hbp::can_win(ex[r])) best = std::max<unsigned long long>(best, hbp::pack_key(ex[r], (uint32_t) r));
        }
    // brute force: argmax_rows' rule
    int bi = 0;
    float bv = hbp::neg_inf();
    for (int r = 0; r < n; ++r)
        if (ex[r] > bv) { bv = ex[r]; bi = r; }
    const int got = best != 0 ? (int) hbp::key_row(best) : 0;
    if (got != bi) {
        ++run.wrong;
        std::fprintf(stderr, "  [%s] WRONG argmax: got %d (%.9g) brute force %d (%.9g)\n", what, got, best ? hbp::key_value(best) : 0.0f, bi, bv);
    }
    if (best != 0 && hbp::key_value(best) != bv && !(bv == 0.0f)) {
        ++run.wrong;
        std::fprintf(stderr, "  [%s] WRONG value\n", what);
    }
    if (exact_out) *exact_out = ex;
    return run;
}

std::vector<float> make_x(std::mt19937& rng, int n, int mode) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(n);
    for (float& v : x) v = nd(rng);
    if (mode == 1) x[rng() % n] *= 400.0f;                                    // one big outlier
    if (mode == 2) for (float& v : x) v *= 1e-3f;                              // small
    if (mode == 3) for (int i = 0; i < n; ++i) x[i] *= (i % 32 == 0) ? 50.0f : 0.02f;   // heavy block structure
    if (mode == 4) std::fill(x.begin(), x.end(), 0.0f);                        // zero
    if (mode == 5) for (float& v : x) v *= 300.0f;                             // large
    return x;
}

void plant(Head& h, int row, const std::vector<float>& x, std::mt19937& rng) {
    // a row aligned with x: levels follow x's sign and size, scales large
    for (int sb = 0; sb < h.nsb; ++sb) {
        uint8_t* b = &h.w[((size_t) row * h.nsb + sb) * 210];
        std::memset(b, 0, 192);
        for (int s = 0; s < 16; ++s) b[192 + s] = (uint8_t) (int8_t) 20;
        const uint16_t d = hbp::float_to_half_rn(0.02f);
        b[208] = (uint8_t) (d & 0xff);
        b[209] = (uint8_t) (d >> 8);
        for (int n = 0; n < 2; ++n)
            for (int l = 0; l < 32; ++l)
                for (int qid = 0; qid < 4; ++qid) {
                    const float xv = x[sb * 256 + n * 128 + qid * 32 + l];
                    const int q = std::max(0, std::min(63, 32 + (int) std::lrintf(xv * 8.0f)));
                    uint8_t& qlb = b[64 * n + ((qid & 1) ? 32 : 0) + l];
                    qlb |= (uint8_t) (qid < 2 ? (q & 15) : ((q & 15) << 4));
                    b[128 + 32 * n + l] |= (uint8_t) (((q >> 4) & 3) << (2 * qid));
                }
    }
    (void) rng;
}

void test_rule() {
    std::mt19937 rng(15);
    long total_rows = 0;
    long viol = 0, wrong = 0, surv = 0, surv_pre = 0;
    struct Cfg { int n_in, n_out; float dmin, dmax; };
    const Cfg cfgs[] = {{256, 61, 0.001f, 0.02f}, {512, 300, 0.0005f, 0.05f}, {1024, 200, 0.0001f, 0.2f}, {2560, 120, 0.004f, 0.012f}, {512, 1, 0.01f, 0.02f}};
    for (const Cfg& c : cfgs) {
        for (int mode = 0; mode <= 5; ++mode) {
            for (int rep = 0; rep < 3; ++rep) {
                Head h = build(rng, c.n_in, c.n_out, c.dmin, c.dmax);
                std::vector<float> x = make_x(rng, c.n_in, mode);
                // planted structure
                const int kind = rep;   // 0 none, 1 planted argmax at the ends, 2 equal rows + near rows
                if (kind == 1 && c.n_out > 2) {
                    plant(h, (mode & 1) ? c.n_out - 1 : 0, x, rng);
                } else if (kind == 2 && c.n_out > 12) {
                    plant(h, 5, x, rng);
                    std::memcpy(&h.w[(size_t) 11 * h.nsb * 210], &h.w[(size_t) 5 * h.nsb * 210], (size_t) h.nsb * 210);   // an equal row: the lower index must win
                    std::memcpy(&h.w[(size_t) 7 * h.nsb * 210], &h.w[(size_t) 5 * h.nsb * 210], (size_t) h.nsb * 210);
                    h.w[((size_t) 7 * h.nsb) * 210 + 3] ^= 1;   // one level off: a near tie
                }
                plane(h);
                const Act a = quantize_act(x);
                char what[96];
                std::snprintf(what, sizeof what, "n_in=%d n_out=%d mode=%d kind=%d", c.n_in, c.n_out, mode, kind);
                const Run r = pipeline(h, a, what);
                total_rows += c.n_out;
                viol += r.viol;
                wrong += r.wrong;
                surv += r.survivors;
                surv_pre += r.survivors_pre;
            }
        }
    }
    CHECK(viol == 0, "%ld rows with the float logit outside its bounds", viol);
    CHECK(wrong == 0, "%ld wrong argmax", wrong);
    std::printf("rule: %ld rows, bound violations %ld, wrong argmax %ld; survivors %.1f%% of rows (%.1f%% before the seed row; random Q6_K bytes have a far larger residual than a trained head)\n",
                total_rows, viol, wrong, 100.0 * surv / total_rows, 100.0 * surv_pre / total_rows);

    // degenerate heads: every row equal -> token 0, all survive; x = 0 -> token 0
    {
        Head h = build(rng, 512, 40, 0.005f, 0.01f);
        for (int r = 1; r < h.n_out; ++r) std::memcpy(&h.w[(size_t) r * h.nsb * 210], &h.w[0], (size_t) h.nsb * 210);
        plane(h);
        const Act a = quantize_act(make_x(rng, 512, 0));
        const Run r = pipeline(h, a, "all rows equal");
        CHECK(r.wrong == 0 && r.survivors == h.n_out, "all rows equal: survivors %d", r.survivors);
    }
}

// a wide head with a planted winner: the prune fraction the box should see is about this (informational + a floor for a trained-like head)
void test_prune_fraction() {
    std::mt19937 rng(16);
    Head h = build(rng, 2560, 2000, 0.002f, 0.004f);
    // shrink the random weights' level spread so rows look like a trained head's small, correlated weights: low 4 bits and scales small
    for (int r = 0; r < h.n_out; ++r)
        for (int sb = 0; sb < h.nsb; ++sb) {
            uint8_t* b = &h.w[((size_t) r * h.nsb + sb) * 210];
            for (int j = 0; j < 128; ++j) b[j] = (uint8_t) (((b[j] & 0x0f) % 3) | ((((b[j] >> 4) & 0x0f) % 3) << 4));
            for (int j = 0; j < 64; ++j) b[128 + j] = (uint8_t) (0x55 + ((rng() & 1) ? 0x50 : 0) );
        }
    std::vector<float> x = make_x(rng, 2560, 0);
    plant(h, 777, x, rng);
    plane(h);
    const Act a = quantize_act(x);
    const Run r = pipeline(h, a, "prune fraction");
    CHECK(r.wrong == 0 && r.viol == 0, "prune fraction case");
    std::printf("prune-fraction case (2000 x 2560, planted winner): survivors %d of %d (%.2f%% pruned), before the seed row %d\n", r.survivors, h.n_out,
                100.0 * (1.0 - (double) r.survivors / h.n_out), r.survivors_pre);
}

}  // namespace

int main() {
    test_half();
    test_keys();
    test_q6k_decode();
    test_quantize_block();
    test_rule();
    test_prune_fraction();
    if (g_fail != 0) {
        std::fprintf(stderr, "head_bound_prune_rule_test: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("head_bound_prune_rule_test: PASS\n");
    return 0;
}
