// tests/core/q2_0_scalar_ref_test.cpp - the Q2_0 (GGML type 42) CPU expert rows against an INDEPENDENT scalar reference of the
// GGUF block format, for the verify-window token counts of the Q2_0 pack program (1..12 tokens: the rows kernels take 4 tokens a
// pass and split a wider group).
//
// Block (18 bytes, 64 values): fp16 d, then 16 code bytes; value v (0..63) has the 2-bit code (qs[v / 4] >> (2 (v % 4))) & 3 and the
// weight d * (code - 1) (codes 0..3 -> -1, 0, +1, +2).  The activation is Strata's int8 form (ActQ: q, one fp32 scale per 32 values
// = two chunks per block).  Reference, in double: y[r] = sum_b d_b * sum_c scale[2 b + c] * sum_{i < 32} (code - 1) * q[64 b + 32 c + i].
//
// The reference does not look at the kernels' unpack, the hx correction or the 4-token split, so it pins the dequant ORDER and the -1
// offset of type 42 against those.  q2_fast_parity_test checks the fast kernel against the legacy one; this checks the legacy one
// (and the dispatcher q2_rows_any, the entry the pool calls, and the fast kernel) against the format.
//
// Checked: |kernel - reference| <= 2e-5 * sum |terms| + 1e-30 per output (fp32 accumulation over 40 blocks); and, informational, how
// many tokens' outputs differ bitwise between a token alone and the same token inside a 12-token group on each kernel (a verify
// window must not change a token's answer; reported as a count, not failed here: a bit difference in the last place is not a
// format error).  Exit 0 = PASS, 1 = FAIL, 77 = no AVX2.
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

namespace c = strata::kernels::cpu;

namespace {

struct Rng {
    uint64_t s = 0x2545F4914F6CDD1Dull;
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    float uni() { return (float) ((next() >> 40) & 0xFFFFFF) / 16777216.f; }
    float gauss() {
        float a = 0.f;
        for (int i = 0; i < 6; ++i) a += uni();
        return a - 3.f;
    }
};

float half_to_float(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e == 0) {
        const float f = std::ldexp((float) m, -24);
        return s ? -f : f;
    }
    const uint32_t u = s | ((e + 112) << 23) | (m << 13);   // normal numbers only (the generator never makes Inf / NaN)
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

constexpr int BB = 18;

struct Case { int rows, nb; };

using RowsFn = void (*)(const uint8_t*, size_t, int, const c::ActQ* const*, int, float* const*, int, int);

struct Kernel { const char* name; RowsFn fn; };

}  // namespace

int main() {
    if (!c::cpu_avx2_ok()) {
        std::printf("q2_0_scalar_ref_test: no AVX2 on this CPU - skipped\n");
        return 77;
    }
    Rng g;
    const Case cases[] = {{640, 40}, {2560, 10}, {37, 3}, {64, 2}};   // gate/up, down, odd shapes
    const Kernel kernels[] = {
        {"q2_rows_any", c::q2_rows_any},
        {"avx2 legacy", c::q2_0_gguf_rows_multi_avx2_legacy},
        {"avx2 fast", c::q2_0_gguf_rows_multi_avx2_fast},
    };
    long long outputs = 0, bad = 0, window_diff = 0, window_total = 0;
    double worst = 0.0;
    for (const Case& cs : cases) {
        const int rows = cs.rows, nb = cs.nb, n = nb * 64;
        const size_t row_bytes = (size_t) nb * BB;
        std::vector<uint8_t> w((size_t) rows * row_bytes);
        for (auto& b : w) b = (uint8_t) (g.next() & 0xff);
        for (int r = 0; r < rows; ++r)
            for (int b = 0; b < nb; ++b) {   // a normal fp16 scale, +-[2^-8, 2^-4)
                const uint64_t x = g.next();
                const uint16_t h = (uint16_t) ((((x >> 40) & 1) << 15) | ((7u + (x >> 8) % 4u) << 10) | (x & 0x3ffu));
                std::memcpy(&w[(size_t) r * row_bytes + (size_t) b * BB], &h, 2);
            }
        static std::unique_ptr<c::ActQ> act[12];
        for (int t = 0; t < 12; ++t) {
            if (!act[t]) act[t] = std::make_unique<c::ActQ>();
            std::vector<float> x((size_t) n);
            for (int k = 0; k < n / 32; ++k) {
                const float mag = std::ldexp(1.f, (int) (g.next() % 8) - 4);
                for (int j = 0; j < 32; ++j) x[(size_t) k * 32 + j] = mag * g.gauss();
            }
            c::act_quant_q8_1_avx2(x.data(), n, *act[t]);
        }
        // the reference, in double, for every (token, row), and the sum of |terms| it is judged against
        std::vector<double> ref((size_t) 12 * rows), mag((size_t) 12 * rows);
        for (int t = 0; t < 12; ++t)
            for (int r = 0; r < rows; ++r) {
                double s = 0.0, m = 0.0;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* blk = &w[(size_t) r * row_bytes + (size_t) b * BB];
                    uint16_t hd;
                    std::memcpy(&hd, blk, 2);
                    const double d = half_to_float(hd);
                    for (int ch = 0; ch < 2; ++ch) {
                        long long isum = 0, iabs = 0;
                        for (int i = 0; i < 32; ++i) {
                            const int v = ch * 32 + i;
                            const int code = (blk[2 + v / 4] >> (2 * (v % 4))) & 3;
                            const int q = act[t]->q[b * 64 + v];
                            isum += (long long) (code - 1) * q;
                            iabs += (long long) std::abs(code - 1) * std::abs(q);
                        }
                        s += d * (double) act[t]->scale[2 * b + ch] * (double) isum;
                        m += std::fabs(d) * (double) act[t]->scale[2 * b + ch] * (double) iabs;
                    }
                }
                ref[(size_t) t * rows + r] = s;
                mag[(size_t) t * rows + r] = m;
            }
        for (const Kernel& K : kernels) {
            std::vector<float> alone((size_t) 12 * rows, 0.f);   // token t on its own
            for (int t = 0; t < 12; ++t) {
                const c::ActQ* ap[1] = {act[t].get()};
                float* op[1] = {alone.data() + (size_t) t * rows};
                K.fn(w.data(), row_bytes, nb, ap, 1, op, 0, rows);
            }
            for (int nt = 1; nt <= 12; ++nt) {
                const c::ActQ* ap[12];
                std::vector<float> out((size_t) nt * rows, -7.f);
                float* op[12];
                for (int t = 0; t < nt; ++t) { ap[t] = act[t].get(); op[t] = out.data() + (size_t) t * rows; }
                const int r0 = nt % 3 == 0 ? rows / 3 : 0;   // a row range that does not start at 0 (the pool cuts rows anywhere)
                K.fn(w.data(), row_bytes, nb, ap, nt, op, r0, rows);
                for (int t = 0; t < nt; ++t)
                    for (int r = r0; r < rows; ++r) {
                        const double y = out[(size_t) t * rows + r], e = ref[(size_t) t * rows + r];
                        const double tol = 2e-5 * mag[(size_t) t * rows + r] + 1e-30;
                        const double err = std::fabs(y - e) / (mag[(size_t) t * rows + r] + 1e-30);
                        if (err > worst) worst = err;
                        ++outputs;
                        if (!(std::fabs(y - e) <= tol)) {
                            if (bad < 8)
                                std::printf("  MISMATCH [%s] rows %d nb %d nt %d t %d r %d: kernel %.9g ref %.9g (tol %.3g)\n", K.name, rows, nb, nt, t, r, y, e, tol);
                            ++bad;
                        }
                        if (nt == 12) {
                            ++window_total;
                            uint32_t u1, u2;
                            const float a1 = alone[(size_t) t * rows + r], a2 = out[(size_t) t * rows + r];
                            std::memcpy(&u1, &a1, 4);
                            std::memcpy(&u2, &a2, 4);
                            if (u1 != u2) ++window_diff;
                        }
                    }
                for (int t = 0; t < nt; ++t)   // rows below r0 must be untouched
                    for (int r = 0; r < r0; ++r)
                        if (out[(size_t) t * rows + r] != -7.f) { ++bad; std::printf("  WROTE below r0 [%s]\n", K.name); }
            }
        }
    }
    std::printf("q2_0_scalar_ref_test: %lld outputs over 3 kernels x 12 token counts, worst relative error %.3g of sum|terms|, %lld mismatches; "
                "token-alone vs 12-token group: %lld of %lld outputs differ bitwise (informational) -> %s\n",
                outputs, worst, bad, window_diff, window_total, bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 1;
}
