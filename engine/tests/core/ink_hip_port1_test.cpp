// engine/tests/core/ink_hip_port1_test.cpp - the pure logic of the ink-port1 HIP switches (no GPU, no HIP).
//  - STRATA_INK_DEC_SPLITS: parsing, the per-row split count, the key ranges (every key in exactly one split), and a host model of the split-KV
//    online softmax (same walk and merge order as k3_flash_splitkv_part_dyn / _reduce_dyn): N splits agree with the double-precision reference to a
//    float tolerance, are deterministic run to run, and the shipped 4 is reproduced bit for bit when the row is below the threshold.
//    N != 4 is NOT bit-exact to 4 (reduction order); the test requires the tolerance, not equality.
//  - STRATA_INK_GFX11_FAST: the arch selection predicate (gfx1100..gfx1103 yes, gfx1151 / gfx1201 / gfx1030 no, EP-2 no, off by default).
// MIT License - Copyright (c) 2026 Strata contributors
#include "ink_hip_port1.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::inkling2::port1;

namespace {
int failed = 0;
#define CHECK(expr)                                                                         \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);            \
            ++failed;                                                                       \
        }                                                                                   \
    } while (0)

// One head, one value dimension: score[k] for key k in [0, cur_pos], value[k]; optional sink logit (counted once, in split 0, wave 0).
// Mirrors k3_flash_splitkv_part_dyn (per-wave online softmax over kp = beg + wave, step 8, then the in-block merge over waves 0..7 in order) and
// k3_flash_splitkv_reduce_dyn (merge of the splits 0..n_eff-1 in order).  float arithmetic like the kernel (expf instead of __expf).
float split_attention(const std::vector<float>& score, const std::vector<float>& val, bool has_sink, float sink, int n_cfg, int swa_window, int cur_pos, int min_ctx) {
    const int n_eff = dec_splits_eff(n_cfg, swa_window, cur_pos, min_ctx);
    struct Part { float o, gmax, s; };
    std::vector<Part> parts(n_eff);
    for (int sp = 0; sp < n_eff; ++sp) {
        const SplitRange rg = dec_split_range(n_eff, sp, swa_window, cur_pos);
        float wmax[8], wsum[8], wo[8];
        for (int w = 0; w < 8; ++w) {
            float max_l = (sp == 0 && w == 0 && has_sink) ? sink : -1e30f;
            float sum_e = (sp == 0 && w == 0 && has_sink) ? 1.0f : 0.0f;
            float o = 0.0f;
            for (int kp = rg.beg + w; kp < rg.end; kp += 8) {
                const float nm = std::max(max_l, score[kp]);
                const float alpha = std::exp(max_l - nm);
                const float beta = std::exp(score[kp] - nm);
                o = std::fma(o, alpha, beta * val[kp]);
                sum_e = std::fma(sum_e, alpha, beta);
                max_l = nm;
            }
            wmax[w] = max_l; wsum[w] = sum_e; wo[w] = o;
        }
        float gmax = -1e30f;
        for (int w = 0; w < 8; ++w) gmax = std::max(gmax, wmax[w]);
        float tot = 0.0f, r = 0.0f;
        for (int w = 0; w < 8; ++w)
            if (wsum[w] > 0.0f) { const float wt = std::exp(wmax[w] - gmax); tot += wt * wsum[w]; r = std::fma(wt, wo[w], r); }
        parts[sp] = {r, gmax, tot};
    }
    float gmax = -1e30f;
    for (int s = 0; s < n_eff; ++s) gmax = std::max(gmax, parts[s].gmax);
    float tot = 0.0f, r = 0.0f;
    for (int s = 0; s < n_eff; ++s)
        if (parts[s].s > 0.0f) { const float wt = std::exp(parts[s].gmax - gmax); tot += wt * parts[s].s; r = std::fma(wt, parts[s].o, r); }
    return r / std::max(tot, 1e-30f);
}

double reference_attention(const std::vector<float>& score, const std::vector<float>& val, bool has_sink, float sink, int swa_window, int cur_pos) {
    const int k_start = (swa_window > 0 && cur_pos >= swa_window) ? (cur_pos - swa_window + 1) : 0;
    double mx = has_sink ? sink : -1e30;
    for (int k = k_start; k <= cur_pos; ++k) mx = std::max(mx, (double) score[k]);
    double tot = has_sink ? std::exp((double) sink - mx) : 0.0, o = 0.0;
    for (int k = k_start; k <= cur_pos; ++k) { const double e = std::exp((double) score[k] - mx); tot += e; o += e * val[k]; }
    return o / tot;
}
}  // namespace

int main() {
    // ---- parsing ----
    CHECK(!flag_on(nullptr)); CHECK(!flag_on("")); CHECK(!flag_on("0")); CHECK(!flag_on("11")); CHECK(!flag_on("true")); CHECK(flag_on("1"));
    CHECK(dec_splits_parse(nullptr) == 4); CHECK(dec_splits_parse("") == 4); CHECK(dec_splits_parse("0") == 4); CHECK(dec_splits_parse("4") == 4);
    CHECK(dec_splits_parse("8") == 8); CHECK(dec_splits_parse("16") == 16); CHECK(dec_splits_parse("32") == 32);
    CHECK(dec_splits_parse("5") == 4); CHECK(dec_splits_parse("64") == 4); CHECK(dec_splits_parse("-8") == 4); CHECK(dec_splits_parse("8x") == 4);
    CHECK(dec_splits_parse("99999999999999999999") == 4);
    CHECK(dec_splits_min_ctx_parse(nullptr) == 8192); CHECK(dec_splits_min_ctx_parse("") == 8192); CHECK(dec_splits_min_ctx_parse("0") == 0);
    CHECK(dec_splits_min_ctx_parse("1024") == 1024); CHECK(dec_splits_min_ctx_parse("x") == 8192); CHECK(dec_splits_min_ctx_parse("-1") == 8192);

    // ---- per-row split count ----
    CHECK(dec_splits_eff(4, 0, 100000, 8192) == 4);              // off
    CHECK(dec_splits_eff(16, 0, 8191, 8192) == 4);               // below the threshold
    CHECK(dec_splits_eff(16, 0, 8192, 8192) == 16);              // at it
    CHECK(dec_splits_eff(16, 1024, 100000, 8192) == 4);          // sliding-window visit keeps 4
    CHECK(dec_splits_eff(8, 0, 0, 0) == 8);                      // MIN_CTX=0: every global row
    CHECK(dec_splits_eff(16, 0, 20000, 8192) == dec_splits_eff(16, 0, 20000, 8192));   // a function of the row only

    // ---- every key of the window lies in exactly one split ----
    for (int n : {4, 8, 16, 32})
        for (int swa : {0, 1024})
            for (int pos : {0, 1, 5, 63, 64, 1023, 1024, 1025, 4095, 8191, 8192, 9000, 32767, 100003}) {
                const int k_start = (swa > 0 && pos >= swa) ? (pos - swa + 1) : 0;
                std::vector<int> cnt(pos + 1, 0);
                int prev_end = k_start;
                for (int sp = 0; sp < n; ++sp) {
                    const SplitRange r = dec_split_range(n, sp, swa, pos);
                    if (r.beg < r.end) {
                        CHECK(r.beg == prev_end);            // contiguous, in order
                        prev_end = r.end;
                    }
                    for (int k = std::max(r.beg, 0); k < std::min(r.end, pos + 1); ++k) ++cnt[k];
                }
                int bad = 0;
                for (int k = k_start; k <= pos; ++k) bad += (cnt[k] != 1);
                CHECK(bad == 0);
                CHECK(prev_end == pos + 1);
            }

    // ---- split-KV online softmax: tolerance to the reference, determinism, 4 reproduced bit for bit below the threshold ----
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 2.5f);
    int cases = 0;
    double worst4 = 0.0, worst8 = 0.0, worst16 = 0.0, worst32 = 0.0;
    for (int pos : {100, 1500, 8191, 8192, 9000, 20000, 40000}) {
        std::vector<float> sc(pos + 1), v(pos + 1);
        for (int i = 0; i <= pos; ++i) { sc[i] = nd(rng); v[i] = nd(rng); }
        for (bool sink : {false, true}) {
            const double ref = reference_attention(sc, v, sink, 1.5f, 0, pos);
            const float a4 = split_attention(sc, v, sink, 1.5f, 4, 0, pos, 8192);
            const float a4b = split_attention(sc, v, sink, 1.5f, 4, 0, pos, 8192);
            CHECK(std::memcmp(&a4, &a4b, 4) == 0);                                   // deterministic
            for (int n : {8, 16, 32}) {
                const float an = split_attention(sc, v, sink, 1.5f, n, 0, pos, 8192);
                const float an2 = split_attention(sc, v, sink, 1.5f, n, 0, pos, 8192);
                CHECK(std::memcmp(&an, &an2, 4) == 0);                               // deterministic
                if (pos < 8192) CHECK(std::memcmp(&an, &a4, 4) == 0);                // below the threshold: the shipped 4, same bits
                const double err = std::fabs((double) an - ref) / (std::fabs(ref) + 1e-3);
                CHECK(err < 2e-5);
                (n == 8 ? worst8 : n == 16 ? worst16 : worst32) = std::max(n == 8 ? worst8 : n == 16 ? worst16 : worst32, err);
            }
            worst4 = std::max(worst4, std::fabs((double) a4 - ref) / (std::fabs(ref) + 1e-3));
            CHECK(std::fabs((double) a4 - ref) / (std::fabs(ref) + 1e-3) < 2e-5);
            ++cases;
        }
    }
    // a sliding-window row keeps 4 whatever N is
    {
        std::vector<float> sc(5001), v(5001);
        for (int i = 0; i <= 5000; ++i) { sc[i] = nd(rng); v[i] = nd(rng); }
        const float a = split_attention(sc, v, true, 0.5f, 4, 1024, 5000, 0);
        const float b = split_attention(sc, v, true, 0.5f, 32, 1024, 5000, 0);
        CHECK(std::memcmp(&a, &b, 4) == 0);
        CHECK(std::fabs((double) a - reference_attention(sc, v, true, 0.5f, 1024, 5000)) < 2e-5 * 8);
    }

    // ---- gfx11 fast set gate ----
    CHECK(gfx11_fast_arch("gfx1100")); CHECK(gfx11_fast_arch("gfx1101")); CHECK(gfx11_fast_arch("gfx1102")); CHECK(gfx11_fast_arch("gfx1103"));
    CHECK(gfx11_fast_arch("gfx1100:sramecc-:xnack-"));
    CHECK(!gfx11_fast_arch("gfx1151")); CHECK(!gfx11_fast_arch("gfx1150")); CHECK(!gfx11_fast_arch("gfx1201")); CHECK(!gfx11_fast_arch("gfx1030"));
    CHECK(!gfx11_fast_arch("gfx11000")); CHECK(!gfx11_fast_arch("gfx110")); CHECK(!gfx11_fast_arch("")); CHECK(!gfx11_fast_arch(nullptr));
    CHECK(gfx11_fast_applies("gfx1100", false, false, true));
    CHECK(gfx11_fast_applies("gfx1101:sramecc-:xnack-", false, false, true));
    CHECK(!gfx11_fast_applies("gfx1100", false, false, false));    // switch off: never
    CHECK(!gfx11_fast_applies("gfx1100", false, true, true));      // two-GPU split: never
    CHECK(!gfx11_fast_applies("gfx1100", true, false, true));      // a gfx1100 that reports integrated: no
    CHECK(gfx11_fast_applies("gfx1103", true, false, true));       // gfx1103 is an iGPU by construction
    CHECK(!gfx11_fast_applies("gfx1151", false, false, true));     // Strix Halo has its own gate
    CHECK(!gfx11_fast_applies("gfx1201", false, false, true));
    CHECK(gfx11_fast_chunk(nullptr) == 2048); CHECK(gfx11_fast_chunk("") == 2048); CHECK(gfx11_fast_chunk("4096") == 4096);
    CHECK(gfx11_fast_chunk("63") == 2048); CHECK(gfx11_fast_chunk("16385") == 2048); CHECK(gfx11_fast_chunk("x") == 2048); CHECK(gfx11_fast_chunk("64") == 64);

    std::printf("ink_hip_port1_test: %s (%d split cases; worst rel err vs double: n=4 %.2e, 8 %.2e, 16 %.2e, 32 %.2e)\n", failed ? "FAILED" : "ok", cases, worst4, worst8, worst16, worst32);
    return failed ? 1 : 0;
}
