// engine/tests/core/ink_hip_cap_test.cpp - the pure logic of the ink-cap HIP switches (no GPU, no HIP).
//  - split-KV geometry of STRATA_INK_GQA_SHARED: every key of the prefix in exactly one split, whole 64-token pages, the split count a function of the length.
//  - a host model of the shared-K/V split attention: the merge of the splits (fixed order) agrees with the double-precision softmax; one K/V read serves several queries.
//  - STRATA_INK_KV_INT8: the quantiser (scale = max/127, error bound scale/2, clamp, all-zero token).
//  - STRATA_INK_DF2_KV_COST: off = the shipped window model, the term grows with position and rows, a longer context never picks a bigger window.
// MIT License - Copyright (c) 2026 Strata contributors
#include "ink_hip_cap.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::inkling2::cap;

namespace {
int failed = 0;
#define CHECK(expr)                                                                         \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);            \
            ++failed;                                                                       \
        }                                                                                   \
    } while (0)

void test_parse() {
    CHECK(parse_range(nullptr, 4, 32, 16) == 16);
    CHECK(parse_range("", 4, 32, 16) == 16);
    CHECK(parse_range("8", 4, 32, 16) == 8);
    CHECK(parse_range("3", 4, 32, 16) == 16);
    CHECK(parse_range("33", 4, 32, 16) == 16);
    CHECK(parse_range("-8", 4, 32, 16) == 16);
    CHECK(parse_range("8x", 4, 32, 16) == 16);
    CHECK(flag_on("1") && !flag_on("0") && !flag_on("") && !flag_on(nullptr) && !flag_on("11") && !flag_on("true"));
    CHECK(kv_cost_parse(nullptr) == 0.0 && kv_cost_parse("") == 0.0 && kv_cost_parse("0") == 0.0 && kv_cost_parse("-1") == 0.0 && kv_cost_parse("x") == 0.0);
    CHECK(kv_cost_parse("0.5") == 0.5 && kv_cost_parse("2") == 2.0 && kv_cost_parse("1000") == 0.0);
}

void test_geometry() {
    CHECK(gqa_n_eff(0, 16, 256) == 1);
    CHECK(gqa_n_eff(1, 16, 256) == 1);
    CHECK(gqa_n_eff(256, 16, 256) == 1);
    CHECK(gqa_n_eff(257, 16, 256) == 2);
    CHECK(gqa_n_eff(4096, 16, 256) == 16);
    CHECK(gqa_n_eff(1000000, 16, 256) == 16);
    CHECK(gqa_n_eff(1000000, 32, 256) == 32);
    for (int len : {0, 1, 63, 64, 65, 255, 256, 257, 1000, 4096, 29500, 118000}) {
        for (int n_cfg : {4, 8, 16, 32}) {
            for (int chunk : {64, 256, 1024}) {
                const int n = gqa_n_eff(len, n_cfg, chunk);
                CHECK(n >= 1 && n <= n_cfg);
                std::vector<int> hit(static_cast<size_t>(len), 0);
                int prev_end = 0;
                for (int sp = 0; sp < n; ++sp) {
                    const KeyRange r = gqa_split_range(len, n, sp);
                    CHECK(r.beg >= prev_end || r.beg == r.end);       // ranges are ordered and disjoint
                    CHECK(r.beg % 64 == 0 || r.beg == len);           // whole pages
                    for (int k = r.beg; k < r.end; ++k) ++hit[k];
                    if (r.end > r.beg) prev_end = r.end;
                }
                for (int k = 0; k < len; ++k) CHECK(hit[k] == 1);
                CHECK(gqa_split_chunk(len, n) % 64 == 0);
            }
        }
    }
}

// Host model of k3_gqa_shared_part + _reduce for ONE query: per wave online softmax over kp = beg + wave, step 8; 8-wave merge in order; merge of the splits in
// order; optional tree partial last; sink counted once (split 0, wave 0).  Compared with the double-precision softmax.
struct Part { float o, gmax, s; };
Part wave_merge(const std::vector<float>& sc, const std::vector<float>& val, int beg, int end, bool sink0, float sink) {
    float wmax[8], wsum[8], wo[8];
    for (int w = 0; w < 8; ++w) {
        float ml = (w == 0 && sink0) ? sink : -1e30f, se = (w == 0 && sink0) ? 1.0f : 0.0f, o = 0.0f;
        for (int kp = beg + w; kp < end; kp += 8) {
            const float nm = std::max(ml, sc[kp]);
            const float al = std::exp(ml - nm), be = std::exp(sc[kp] - nm);
            o = std::fma(o, al, be * val[kp]);
            se = std::fma(se, al, be);
            ml = nm;
        }
        wmax[w] = ml; wsum[w] = se; wo[w] = o;
    }
    float gmax = -1e30f;
    for (int w = 0; w < 8; ++w) gmax = std::max(gmax, wmax[w]);
    float tot = 0.0f, r = 0.0f;
    for (int w = 0; w < 8; ++w)
        if (wsum[w] > 0.0f) { const float wt = std::exp(wmax[w] - gmax); tot += wt * wsum[w]; r = std::fma(wt, wo[w], r); }
    return Part{r, gmax, tot};
}

float shared_attention(const std::vector<float>& sc, const std::vector<float>& val, int len, int n_cfg, int chunk, bool has_sink, float sink) {
    const int n = gqa_n_eff(len, n_cfg, chunk);
    std::vector<Part> parts;
    for (int sp = 0; sp < n; ++sp) {
        const KeyRange r = gqa_split_range(len, n, sp);
        parts.push_back(wave_merge(sc, val, r.beg, r.end, sp == 0 && has_sink, sink));
    }
    float gmax = -1e30f;
    for (const Part& p : parts) gmax = std::max(gmax, p.gmax);
    float tot = 0.0f, r = 0.0f;
    for (const Part& p : parts)
        if (p.s > 0.0f) { const float wt = std::exp(p.gmax - gmax); tot += wt * p.s; r = std::fma(wt, p.o, r); }
    return r / std::max(tot, 1e-30f);
}

double ref_attention(const std::vector<float>& sc, const std::vector<float>& val, int len, bool has_sink, float sink) {
    double m = has_sink ? sink : -1e300;
    for (int k = 0; k < len; ++k) m = std::max<double>(m, sc[k]);
    double tot = has_sink ? std::exp(static_cast<double>(sink) - m) : 0.0, acc = 0.0;
    for (int k = 0; k < len; ++k) { const double e = std::exp(static_cast<double>(sc[k]) - m); tot += e; acc += e * val[k]; }
    return acc / tot;
}

void test_shared_attention_model() {
    std::mt19937 g(5);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    for (int len : {1, 7, 64, 300, 1025, 4096, 20000}) {
        for (bool sink : {false, true}) {
            std::vector<float> sc(len), val(len);
            for (int k = 0; k < len; ++k) { sc[k] = nd(g); val[k] = nd(g); }
            const double ref = ref_attention(sc, val, len, sink, 0.5f);
            for (int n_cfg : {4, 16, 32}) {
                const float a = shared_attention(sc, val, len, n_cfg, 256, sink, 0.5f);
                const float b = shared_attention(sc, val, len, n_cfg, 256, sink, 0.5f);
                CHECK(std::memcmp(&a, &b, 4) == 0);                    // deterministic
                CHECK(std::fabs(a - ref) <= 2e-5 * std::max(1.0, std::fabs(ref)));
            }
        }
    }
}

void test_kv_int8() {
    std::mt19937 g(9);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    std::vector<float> x(1024);
    for (int rep = 0; rep < 50; ++rep) {
        for (float& v : x) v = nd(g);
        x[rep] = 40.0f * ((rep & 1) ? -1.0f : 1.0f);                   // an outlier decides the scale
        const float s = kv_int8_scale(x.data(), 1024);
        float mx = 0.0f; for (float v : x) mx = std::max(mx, std::fabs(v));
        CHECK(std::fabs(s - mx / 127.0f) <= 1e-6f * mx);
        const float inv = 1.0f / s;
        double se = 0.0, sx = 0.0;
        for (float v : x) {
            const int8_t q = kv_int8_code(v, inv);
            CHECK(q >= -127 && q <= 127);
            const float d = q * s;
            CHECK(std::fabs(d - v) <= 0.5f * s * 1.0001f);             // round to nearest: error <= scale / 2
            se += static_cast<double>(d - v) * (d - v); sx += static_cast<double>(v) * v;
        }
        CHECK(se / sx < 1e-3);                                         // relative energy of the error (outlier of 13 sigma: loose)
        CHECK(kv_int8_code(mx, inv) == 127 || kv_int8_code(mx, inv) == 126);
    }
    std::vector<float> z(16, 0.0f);
    CHECK(kv_int8_scale(z.data(), 16) == 1.0f);
    CHECK(kv_int8_code(0.0f, 1.0f) == 0);
    CHECK(kv_int8_code(1000.0f, 1.0f) == 127 && kv_int8_code(-1000.0f, 1.0f) == -127);
    // the device decode of one packed word (signed bytes, little endian) = the host codes
    const int8_t c[4] = {-127, 5, 0, 127};
    uint32_t w = 0;
    for (int i = 0; i < 4; ++i) w |= static_cast<uint32_t>(static_cast<uint8_t>(c[i])) << (8 * i);
    CHECK(static_cast<int>(w << 24) >> 24 == -127 && static_cast<int>(w << 16) >> 24 == 5 && static_cast<int>(w << 8) >> 24 == 0 && static_cast<int>(w) >> 24 == 127);
}

void test_window_cost() {
    // pref_p: expected tokens of a chain of prefixes, a plausible confident drafter
    double pref[9];
    pref[0] = 1.0;
    double cum = 1.0;
    for (int i = 0; i < 7; ++i) { cum *= 0.8; pref[i + 1] = pref[i] + cum; }
    CHECK(kv_cost_term(5, 30000, 0.0, false) == 0.0);                  // off: no term
    CHECK(kv_cost_term(5, 0, 0.5, false) == 0.0);
    CHECK(kv_cost_term(1, 32768, 0.5, false) == 0.5);
    CHECK(kv_cost_term(5, 65536, 0.5, false) > kv_cost_term(5, 32768, 0.5, false));
    CHECK(kv_cost_term(8, 32768, 0.5, false) > kv_cost_term(4, 32768, 0.5, false));
    CHECK(kv_cost_term(8, 32768, 0.5, true) < kv_cost_term(8, 32768, 0.5, false));
    // off = the shipped choice for every position (the model without the term)
    for (int pos : {100, 8000, 32000, 118000}) {
        const int shipped = pick_window(pref, 8, 3, 4.2, 1.0, pos, 0.0, false);
        CHECK(shipped == pick_window(pref, 8, 3, 4.2, 1.0, 0, 0.0, false));
    }
    // a deeper context never picks a bigger window
    int prev = 99;
    for (int pos : {0, 4096, 16384, 32768, 65536, 118000}) {
        const int m = pick_window(pref, 8, 3, 4.2, 1.0, pos, 0.54, false);
        CHECK(m <= prev);
        prev = m;
    }
    // with the unshared tree kernel a 118K context needs a smaller window than none at all; the shared kernel (smaller row slope) keeps a bigger one
    CHECK(pick_window(pref, 8, 3, 4.2, 1.0, 118000, 0.54, false) <= pick_window(pref, 8, 3, 4.2, 1.0, 118000, 0.54, true));
    CHECK(pick_window(pref, 8, 3, 4.2, 1.0, 118000, 0.54, true) <= pick_window(pref, 8, 3, 4.2, 1.0, 0, 0.0, false));
}
}  // namespace

int main() {
    test_parse();
    test_geometry();
    test_shared_attention_model();
    test_kv_int8();
    test_window_cost();
    if (failed) { std::fprintf(stderr, "ink_hip_cap_test: %d FAILED\n", failed); return 1; }
    std::printf("ink_hip_cap_test: ok\n");
    return 0;
}
