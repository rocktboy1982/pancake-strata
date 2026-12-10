// src/kernels/cpu/lazy_softmax_test.cpp - LEADS.md Part P lead L4 (STRATA_ATTN_LAZY_RESCALE=T): the lazy online-softmax maximum of the gfx11
// prompt attention (prompt_attn_wmma_body, qsa_prompt_attn.cu), simulated on the host in FP32 with the kernel's own expressions: a chunk of 32
// cells, the running maximum m moves only when the chunk's maximum exceeds it by more than T (or m is -inf), p = exp2(x - m), alpha = exp2(m_old -
// m_new), l = l * alpha + sum p, acc = acc * alpha + p . v, the V scale headroom vtop = 16384 / 2^T.  No GPU.  Checks, for T = 0 (the kernel as it
// was), 1, 2, 4, 8, on random chunks with outliers, long runs of masked cells and a rising maximum:
//   1. the output acc / l agrees with the FP64 reference to 2e-5 relative to the output scale (E1: rounding only);
//   2. every p stays below 2^T, and p * vs * vup stays inside FP16's range (<= 16384 = vtop * 2^T / 2^T) - the reason for the vtop shrink;
//   3. the skip form (acc *= alpha only when some alpha != 1, then acc += p.v) and the fmaf form (NOSKIP) agree to 1e-6 of the scale on a rescaled chunk
//      (two roundings against one) and are BITWISE equal on a chunk with alpha == 1 (checked directly: fma(acc, 1, y) == acc + y);
//   4. T = 0 never leaves m behind (m == the running max), and a larger T skips the rescale on most chunks of a flat score stream.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
struct Out { std::vector<float> o; float p_max = 0.0f, pv_max = 0.0f; int rescaled = 0, chunks = 0; bool m_behind = false; };

// one query row: n cells with scores x[c] (log2 units, -inf = masked), V scales vs[c], values v[c][d] (d = 4), cells in chunks of 32
Out run(const std::vector<float>& x, const std::vector<float>& vs, const std::vector<std::vector<float>>& v, int T, bool skip) {
    const int n = (int) x.size(), D = 4;
    Out r; r.o.assign(D, 0.0f);
    float m = -INFINITY, l = 0.0f; float acc[4] = {0, 0, 0, 0};
    for (int c0 = 0; c0 < n; c0 += 32) {
        const int c1 = c0 + 32 < n ? c0 + 32 : n;
        float mx = -INFINITY, vmax = 0.0f;
        for (int c = c0; c < c1; ++c) { mx = std::fmax(mx, x[c]); vmax = std::fmax(vmax, vs[c]); }
        const float m_old = m;
        float m_new = std::fmax(m_old, mx);
        if (T > 0) m_new = (m_old == -INFINITY || mx > m_old + (float) T) ? m_new : m_old;
        float sum = 0.0f;
        std::vector<float> p(32, 0.0f);
        for (int c = c0; c < c1; ++c) { p[c - c0] = x[c] == -INFINITY ? 0.0f : std::exp2(x[c] - m_new); sum += p[c - c0]; r.p_max = std::fmax(r.p_max, p[c - c0]); }
        const float a = m_old == -INFINITY ? 0.0f : std::exp2(m_old - m_new);
        l = std::fma(l, a, sum);
        m = m_new;
        if (m != std::fmax(m_old, mx) && T == 0) r.m_behind = true;
        const float vtop = std::ldexp(16384.0f, -T);
        const float vup = vmax > 0.0f ? vtop / vmax : 0.0f, vdown = vmax * (1.0f / vtop);
        float tmp[4] = {0, 0, 0, 0};
        for (int c = c0; c < c1; ++c) {
            const float pv = p[c - c0] * (vs[c] * vup);
            r.pv_max = std::fmax(r.pv_max, std::fabs(pv));
            for (int d = 0; d < D; ++d) tmp[d] += pv * v[c][d];
        }
        ++r.chunks;
        if (a != 1.0f) ++r.rescaled;
        if (T > 0 && skip) {
            if (a != 1.0f) for (int d = 0; d < D; ++d) acc[d] *= a;
            for (int d = 0; d < D; ++d) acc[d] += tmp[d] * vdown;
        } else {
            for (int d = 0; d < D; ++d) acc[d] = std::fma(acc[d], a, tmp[d] * vdown);
        }
    }
    for (int d = 0; d < D; ++d) r.o[d] = l > 0.0f ? acc[d] / l : 0.0f;
    return r;
}
std::vector<double> ref(const std::vector<float>& x, const std::vector<float>& vs, const std::vector<std::vector<float>>& v) {
    double mx = -INFINITY;
    for (float f : x) mx = std::fmax(mx, (double) f);
    std::vector<double> o(4, 0.0); double l = 0.0;
    for (size_t c = 0; c < x.size(); ++c) {
        if (x[c] == -INFINITY) continue;
        const double p = std::exp2((double) x[c] - mx);
        l += p;
        for (int d = 0; d < 4; ++d) o[d] += p * (double) vs[c] * (double) v[c][d];
    }
    for (double& e : o) e = l > 0 ? e / l : 0.0;
    return o;
}
}  // namespace

int main() {
    std::mt19937 rng(77);
    std::normal_distribution<float> nd(0.f, 1.f);
    int fails = 0;
    const int Ts[] = {0, 1, 2, 4, 8};
    double worst[5] = {};
    long skipped_chunks[5] = {}, chunks_total[5] = {};
    for (int trial = 0; trial < 400; ++trial) {
        const int n = 1 + (int) (rng() % 700);
        const int shape = trial % 4;   // 0 flat scores, 1 outliers, 2 rising maximum, 3 long masked runs
        std::vector<float> x(n), vs(n); std::vector<std::vector<float>> v(n, std::vector<float>(4));
        for (int c = 0; c < n; ++c) {
            float s = nd(rng) * 2.0f;
            if (shape == 1 && rng() % 37 == 0) s += 14.0f;
            if (shape == 2) s += 0.05f * (float) c;
            if (shape == 3 && (c / 40) % 3 == 1) s = -INFINITY;
            x[c] = s;
            vs[c] = 0.01f + std::fabs(nd(rng)) * 0.2f;
            for (int d = 0; d < 4; ++d) v[c][d] = (float) ((int) (rng() % 255) - 127);   // int8 codes
        }
        const std::vector<double> rf = ref(x, vs, v);
        double scale = 1e-30;
        for (double e : rf) scale = std::fmax(scale, std::fabs(e));
        for (int ti = 0; ti < 5; ++ti) {
            const int T = Ts[ti];
            const Out a = run(x, vs, v, T, true), b = run(x, vs, v, T, false);
            double err = 0;
            for (int d = 0; d < 4; ++d) err = std::fmax(err, std::fabs((double) a.o[d] - rf[d]) / scale);
            worst[ti] = std::fmax(worst[ti], err);
            if (err > 2e-5) { std::printf("FAIL T=%d trial %d shape %d: error %.3g of scale\n", T, trial, shape, err); ++fails; }
            if (T > 0 && a.p_max > std::ldexp(1.0f, T) * 1.0001f) { std::printf("FAIL T=%d trial %d: p max %.6g > 2^T\n", T, trial, a.p_max); ++fails; }
            if (a.pv_max > 16384.0f * 1.0001f) { std::printf("FAIL T=%d trial %d: p*vs*vup %.6g outside FP16 headroom\n", T, trial, a.pv_max); ++fails; }
            double sk = 0;
            for (int d = 0; d < 4; ++d) sk = std::fmax(sk, std::fabs((double) a.o[d] - (double) b.o[d]) / scale);
            if (sk > 1e-6) { std::printf("FAIL T=%d trial %d: skip form and fmaf form differ by %.3g of scale\n", T, trial, sk); ++fails; }
            if (T == 0 && a.m_behind) { std::printf("FAIL trial %d: T=0 left the maximum behind\n", trial); ++fails; }
            if (shape == 0) { skipped_chunks[ti] += a.chunks - a.rescaled; chunks_total[ti] += a.chunks; }
        }
    }
    {   // alpha == 1: the multiply is exact, so the skipped form is the fmaf form bit for bit
        std::mt19937 r2(5);
        std::normal_distribution<float> n2(0.f, 100.f);
        for (int i = 0; i < 100000; ++i) {
            const float acc = n2(r2), y = n2(r2) * 0.37f;
            float u = std::fma(acc, 1.0f, y), w = acc + y;
            if (std::memcmp(&u, &w, 4) != 0) { std::printf("FAIL: fma(acc, 1, y) != acc + y\n"); ++fails; break; }
        }
    }
    // a flat score stream: a larger T skips more rescales (T = 0 skips only the chunks that do not raise the maximum)
    for (int ti = 1; ti < 5; ++ti)
        if (chunks_total[ti] > 0 && skipped_chunks[ti] < skipped_chunks[0]) { std::printf("FAIL: T=%d skipped fewer rescales than T=0\n", Ts[ti]); ++fails; }
    std::printf("%s lazy_softmax_test: worst relative error T=0 %.2g, 1 %.2g, 2 %.2g, 4 %.2g, 8 %.2g; rescales skipped on flat streams T=0 %.1f%%, T=2 %.1f%%, T=8 %.1f%%\n",
                fails == 0 ? "PASS" : "FAIL", worst[0], worst[1], worst[2], worst[3], worst[4],
                100.0 * skipped_chunks[0] / (double) chunks_total[0], 100.0 * skipped_chunks[2] / (double) chunks_total[2],
                100.0 * skipped_chunks[4] / (double) chunks_total[4]);
    return fails == 0 ? 0 : 1;
}
