// q36_fa_lazy_test.cpp - host model of the online-softmax rules of k_attn_fa2_wmma (src/qwen35/q36_engine.cu): STRATA_Q36_FA_FAST (E0) and
// STRATA_Q36_FA_LAZY=<thr> (E1, LEADS.md Part L L4).  No GPU: the kernel's per-row recurrence (16-cell tiles, FP16 probabilities, FP32
// running max / sum / accumulator, base-2 exponent) is replayed on the CPU and checked for
//   1. skip-rescale == always-rescale, bit for bit (a multiply by exactly 1.0f is the identity): the E0 claim of STRATA_Q36_FA_FAST;
//   2. lazy = 0 equals the exact running-max rule bit for bit (the default of the new kernel is the old kernel's arithmetic);
//   3. lazy > 0: P never exceeds 2^lazy (FP16-safe for lazy <= 12), and the result stays within an FP16-level distance of a
//      double-precision softmax attention (E1: rounding only), and the max moves less often than with the exact rule;
//   4. the two-cell packing of the transposed V tile writes the same halves to the same places as the one-cell version.
// It tests the arithmetic rules, not the GPU kernel: the kernel's indexing is checked on the box (bench/specs 1910 parity).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int g_fail = 0;
#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            std::printf("FAIL %s:%d %s  ", __FILE__, __LINE__, #c);            \
            std::printf(__VA_ARGS__);                                          \
            std::printf("\n");                                                 \
            ++g_fail;                                                          \
        }                                                                      \
    } while (0)

// round a float to the nearest FP16 value (ties to even) and back; |x| below the FP16 range is enough here (p <= 2^12)
static float half_round(float x) {
    if (x == 0.f || !std::isfinite(x)) return x;
    int e;
    std::frexp(x, &e);                        // x = f * 2^e, f in [0.5, 1)
    const int ee = std::max(e, -13);          // FP16 normals: 11 significant bits above 2^-14; subnormals step 2^-24
    const float ulp = std::ldexp(1.f, ee - 11);
    return std::nearbyint(x / ulp) * ulp;     // nearbyint: ties to even in the default rounding mode
}

struct Out {
    std::vector<float> o;   // the row's output (dims)
    int max_moves = 0;      // tiles on which the running max changed
    float p_max = 0.f;      // the largest probability written
};

// one query row against `n` cells (scores s[], values v[n][d]), tile of 16 cells, scores already scaled to log2 units.
// lazy == 0: exact max rule; lazy > 0: keep the max unless a tile exceeds it by more than `lazy`; skip: skip o *= alpha when alpha == 1.f
static Out row(const std::vector<float>& s, const std::vector<std::vector<float>>& v, int d, float lazy, bool skip) {
    Out r;
    r.o.assign((size_t) d, 0.f);
    float m = -INFINITY, l = 0.f;
    const int n = (int) s.size();
    for (int c0 = 0; c0 < n; c0 += 16) {
        float mx = -INFINITY;
        for (int c = c0; c < std::min(n, c0 + 16); ++c) mx = std::max(mx, s[(size_t) c]);
        const float mn = (lazy > 0.f && m != -INFINITY && mx <= m + lazy) ? m : std::max(m, mx);
        const bool none = mn == -INFINITY;
        float p[16] = {};
        float sum = 0.f;
        for (int c = c0; c < std::min(n, c0 + 16); ++c) {
            p[c - c0] = none ? 0.f : std::exp2(s[(size_t) c] - mn);
            sum += p[c - c0];
        }
        const float alpha = none ? 1.f : std::exp2(m - mn);
        if (mn != m) ++r.max_moves;
        l = l * alpha + sum;
        m = mn;
        if (!(skip && alpha == 1.f))
            for (float& x : r.o) x *= alpha;
        for (int c = c0; c < std::min(n, c0 + 16); ++c) {
            const float ph = half_round(p[c - c0]);   // the P tile is FP16 in LDS
            r.p_max = std::max(r.p_max, ph);
            for (int j = 0; j < d; ++j) r.o[(size_t) j] += ph * half_round(v[(size_t) c][(size_t) j]);
        }
    }
    for (float& x : r.o) x /= l;
    return r;
}

static std::vector<double> reference(const std::vector<float>& s, const std::vector<std::vector<float>>& v, int d) {
    double mx = -1e300;
    for (float x : s) mx = std::max(mx, (double) x);
    double l = 0;
    std::vector<double> o((size_t) d, 0.0);
    for (size_t c = 0; c < s.size(); ++c) {
        const double p = std::exp2((double) s[c] - mx);
        l += p;
        for (int j = 0; j < d; ++j) o[(size_t) j] += p * (double) half_round(v[c][(size_t) j]);
    }
    for (double& x : o) x /= l;
    return o;
}

static bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

int main() {
    std::mt19937 rng(12345);
    const int d = 8;
    int rows = 0;
    long long moves_exact = 0, moves_lazy = 0;
    double worst_rel = 0.0;
    for (int trial = 0; trial < 300; ++trial) {
        const int n = 16 + (int) (rng() % 400);
        std::normal_distribution<float> g(0.f, 1.f);
        const float spread = 0.5f + (float) (rng() % 60) / 4.f;   // 0.5 .. 15.5 log2 units of score spread
        std::vector<float> s((size_t) n);
        const int shape = trial % 3;   // 0: iid, 1: rising (max keeps moving), 2: a late spike
        for (int c = 0; c < n; ++c) {
            s[(size_t) c] = g(rng) * spread;
            if (shape == 1) s[(size_t) c] += spread * 0.05f * (float) c;
            if (shape == 2 && c == n - 3) s[(size_t) c] += 3.f * spread;
        }
        std::vector<std::vector<float>> v((size_t) n, std::vector<float>((size_t) d));
        for (auto& r : v) for (float& x : r) x = g(rng);

        const Out a = row(s, v, d, 0.f, false);   // the old kernel's rule
        const Out b = row(s, v, d, 0.f, true);    // STRATA_Q36_FA_FAST
        CHECK(same_bits(a.o, b.o), "skip-rescale changed bits (trial %d)", trial);   // claims 1 and 2
        CHECK(a.max_moves == b.max_moves, "max moves differ (trial %d)", trial);
        for (const float lazy : {1.f, 4.f, 8.f, 12.f}) {
            const Out c = row(s, v, d, lazy, true);
            CHECK(c.p_max <= std::exp2(lazy) * 1.001f, "p %g above 2^%g (trial %d)", (double) c.p_max, (double) lazy, trial);
            if (lazy == 8.f) {
                const std::vector<double> ref = reference(s, v, d);
                double num = 0, den = 0;
                for (int j = 0; j < d; ++j) {
                    num += (ref[(size_t) j] - (double) c.o[(size_t) j]) * (ref[(size_t) j] - (double) c.o[(size_t) j]);
                    den += ref[(size_t) j] * ref[(size_t) j];
                }
                const double rel = std::sqrt(num / std::max(den, 1e-30));
                worst_rel = std::max(worst_rel, rel);
                CHECK(rel < 5e-3, "lazy 8 relative error %g (trial %d)", rel, trial);
                moves_exact += a.max_moves;
                moves_lazy += c.max_moves;
                CHECK(c.max_moves <= a.max_moves, "lazy moved the max more often (trial %d)", trial);
            }
        }
        ++rows;
    }
    CHECK(moves_lazy < moves_exact, "lazy 8 did not reduce the max moves (%lld vs %lld)", moves_lazy, moves_exact);

    // 4. the two-cell packing of the transposed V tile: word q of the cell c uint4 holds dims 2q (low half) and 2q + 1 (high half)
    for (int t = 0; t < 2000; ++t) {
        uint16_t c0h[8], c1h[8];   // cell c and cell c + 1, 8 dims
        for (int e = 0; e < 8; ++e) { c0h[e] = (uint16_t) rng(); c1h[e] = (uint16_t) rng(); }
        uint32_t a0[4], a1[4];
        std::memcpy(a0, c0h, 16);
        std::memcpy(a1, c1h, 16);
        uint16_t vt_one[8][2] = {}, vt_two[8][2] = {};   // vt[dim][cell], two cells
        for (int e = 0; e < 8; ++e) { vt_one[e][0] = c0h[e]; vt_one[e][1] = c1h[e]; }
        for (int q = 0; q < 4; ++q) {
            const uint32_t w_even = (a0[q] & 0xffffu) | (a1[q] << 16);
            const uint32_t w_odd = (a0[q] >> 16) | (a1[q] & 0xffff0000u);
            std::memcpy(vt_two[2 * q], &w_even, 4);
            std::memcpy(vt_two[2 * q + 1], &w_odd, 4);
        }
        CHECK(std::memcmp(vt_one, vt_two, sizeof(vt_one)) == 0, "pair packing differs (t=%d)", t);
    }

    std::printf("q36_fa_lazy_test: %d rows, max-moves exact %lld vs lazy-8 %lld, worst lazy-8 relative error %.2e: %s\n", rows, moves_exact, moves_lazy, worst_rel,
                g_fail == 0 ? "OK" : "FAILED");
    return g_fail == 0 ? 0 : 1;
}
