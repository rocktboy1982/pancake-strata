// src/kernels/cpu/iq3s_q4.cpp - STRATA_CPU_Q4REPACK (code lead I): the IQ3_S -> Q4-like repack and its AVX-2 gate/up rows.  See iq3s_q4.hpp.
//
// Compiled for AVX2 (cmake/backends/cpu.cmake): nothing here runs before the engine's cpu_avx2_ok() check, and there is no runtime initializer at namespace scope and
// no STL container (the hot-subset store is iq3s_q4_store.cpp, a generic TU).
//
// Arithmetic.  A weight is v = 2c - 15 (c = the nibble, 0..15; v the signed odd value of iq3s_grid * sign).  Per 32-value chunk the IQ3_S rows compute
// madd(maddubs(|v|, sign(a, sgn)), 2s+1); here madd(maddubs(2c, a) - maddubs(15, a), 2s+1): pair-wise sum(a_i * 2c_i) - sum(15 a_i) = sum(a_i * v_i), the SAME int16
// pair sums (|pair| <= 2 * 15 * 127: no saturation anywhere: 2c <= 30 -> 30 * 127 * 2 = 7620), so the same int32 lanes, so the same float bits.
#include "strata/kernels/cpu/iq3s_q4.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>

#include <cmath>
#include <cstring>

namespace strata::kernels::cpu {
namespace {

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }
inline uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }

// (2s+1) as 16 int16 lanes for the 4-bit scale s.  A function-local constant table (built on first use: no static initializer).
struct ScaleTab {
    alignas(32) int16_t v[16][16];
    ScaleTab() {
        for (int s = 0; s < 16; ++s)
            for (int l = 0; l < 16; ++l) v[s][l] = (int16_t) (2 * s + 1);
    }
};
inline const ScaleTab& scale_tab() { static const ScaleTab t; return t; }

// ggml's hsum orders: the multi-token rows' (hadd twice) and ggml-cpu's single-token dot's
inline float hsum_multi(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
inline float hsum_ggml(__m256 x) {
    __m128 s = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

inline void rows_ahead(const uint8_t* blk) {
    _mm_prefetch((const char*) blk + 2048, _MM_HINT_T0);
    _mm_prefetch((const char*) blk + 2048 + 64, _MM_HINT_T0);
}

template <int NT, bool GGML>
void row_dot(const uint8_t* row, int nb, const block_q8_K* const* y, float* res) {
    const ScaleTab& tab = scale_tab();
    const __m256i f15 = _mm256_set1_epi8(15), m1e = _mm256_set1_epi8(0x1e);
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = row + (size_t) i * kIq3sQ4Block;
        rows_ahead(blk);
        __m256i a0[NT], a1[NT];
        for (int t = 0; t < NT; ++t) a0[t] = a1[t] = _mm256_setzero_si256();
        for (int j = 0; j < 4; ++j) {
            // 32 bytes = two 32-value chunks: 2c of the low nibbles (value 64j + p) and of the high ones (64j + 32 + p)
            const __m256i x = _mm256_loadu_si256((const __m256i*) (blk + 32 * j));
            const __m256i c0 = _mm256_and_si256(_mm256_slli_epi16(x, 1), m1e);
            const __m256i c1 = _mm256_and_si256(_mm256_srli_epi16(x, 3), m1e);
            const uint8_t sb = blk[130 + j];
            const __m256i s0 = _mm256_load_si256((const __m256i*) tab.v[sb & 15]);
            const __m256i s1 = _mm256_load_si256((const __m256i*) tab.v[sb >> 4]);
            for (int t = 0; t < NT; ++t) {
                const __m256i y0 = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 64 * j));
                const __m256i y1 = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 64 * j + 32));
                a0[t] = _mm256_add_epi32(a0[t], _mm256_madd_epi16(_mm256_sub_epi16(_mm256_maddubs_epi16(c0, y0), _mm256_maddubs_epi16(f15, y0)), s0));
                a1[t] = _mm256_add_epi32(a1[t], _mm256_madd_epi16(_mm256_sub_epi16(_mm256_maddubs_epi16(c1, y1), _mm256_maddubs_epi16(f15, y1)), s1));
            }
        }
        const float dx = h2f(u16(blk + 128));   // the multi-token rows' h2f(d) * K with K = 1.0f; ggml's dot's d = h2f(d) * y.d, the same product
        for (int t = 0; t < NT; ++t)
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(_mm256_add_epi32(a0[t], a1[t])), accf[t]);
    }
    for (int t = 0; t < NT; ++t) res[t] = GGML ? hsum_ggml(accf[t]) : hsum_multi(accf[t]);
}

template <int NT, bool GGML>
void gu_rows_nt(const uint8_t* q4, size_t row, size_t up_off, int n, const void* const* act, float* const* ff, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot<NT, GGML>(q4 + (size_t) r * row, nb, y, g);
        row_dot<NT, GGML>(q4 + up_off + (size_t) r * row, nb, y, u);
        for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];   // the engine's silu * up, expression for expression
    }
}

}  // namespace

bool iq3s_q4_fmt_ok(const NativeFmt& f) noexcept {
    return f.gu_type == 21 && f.n_embd > 0 && f.n_embd % 256 == 0 && f.n_ff > 0 && f.tail_off == 0 && f.gu_row == (size_t) (f.n_embd / 256) * sizeof(block_iq3_s) &&
           f.up_off == f.gu_row * (size_t) f.n_ff;
}

size_t iq3s_q4_row_bytes(int64_t n_embd) noexcept { return (size_t) (n_embd / 256) * kIq3sQ4Block; }

size_t iq3s_q4_gu_bytes(const NativeFmt& f) noexcept { return 2 * (size_t) f.n_ff * iq3s_q4_row_bytes(f.n_embd); }

namespace {
// one IQ3_S block -> one layout-A block (the signed value of element k: ggml's dequantize_row_iq3_s, integer)
void repack_block(const block_iq3_s& b, uint8_t* o) {
    static const uint8_t kmask[8] = {1, 2, 4, 8, 16, 32, 64, 128};
    int8_t v[256];
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint8_t* qs = b.qs + 8 * ib32;
        const uint32_t qh = b.qh[ib32];
        const uint8_t* sg = b.signs + 4 * ib32;
        for (int l = 0; l < 4; ++l) {
            const uint32_t g1 = iq3s_grid[qs[2 * l + 0] | ((qh << (8 - 2 * l)) & 256)];
            const uint32_t g2 = iq3s_grid[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)];
            for (int j = 0; j < 4; ++j) {
                v[32 * ib32 + 8 * l + j] = (int8_t) (((g1 >> (8 * j)) & 255) * ((sg[l] & kmask[j]) ? -1 : 1));
                v[32 * ib32 + 8 * l + j + 4] = (int8_t) (((g2 >> (8 * j)) & 255) * ((sg[l] & kmask[j + 4]) ? -1 : 1));
            }
        }
    }
    for (int j = 0; j < 4; ++j)
        for (int p = 0; p < 32; ++p) {
            const int c0 = (v[64 * j + p] + 15) / 2, c1 = (v[64 * j + 32 + p] + 15) / 2;   // v is odd, |v| <= 15: 0..15
            o[32 * j + p] = (uint8_t) (c0 | (c1 << 4));
        }
    std::memcpy(o + 128, &b.d, 2);
    std::memcpy(o + 130, b.scales, 4);
    o[134] = o[135] = 0;
}
}  // namespace

void iq3s_q4_repack_gu(const NativeFmt& f, const uint8_t* blob, uint8_t* dst) noexcept {
    const size_t nb = (size_t) (f.n_embd / 256);
    const size_t rows = (size_t) f.n_ff;
    for (int m = 0; m < 2; ++m) {   // gate, then up
        const uint8_t* src = blob + (m == 0 ? 0 : f.up_off);
        uint8_t* out = dst + (size_t) m * rows * nb * kIq3sQ4Block;
        for (size_t r = 0; r < rows; ++r)
            for (size_t i = 0; i < nb; ++i) {
                block_iq3_s b;
                std::memcpy(&b, src + r * f.gu_row + i * sizeof(block_iq3_s), sizeof b);   // the blob is unaligned for a block in general
                repack_block(b, out + (r * nb + i) * kIq3sQ4Block);
            }
    }
}

void iq3s_q4_gu_rows(bool ggml_order, const NativeFmt& f, const uint8_t* q4, const void* const* act, int nt, float* const* ff, int r0, int r1) {
    if (nt < 1 || nt > kIq3sQ4MaxTokens || r1 <= r0) return;
    const size_t row = iq3s_q4_row_bytes(f.n_embd);
    const size_t up_off = (size_t) f.n_ff * row;
    const int n = (int) f.n_embd;
    if (ggml_order && nt == 1) { gu_rows_nt<1, true>(q4, row, up_off, n, act, ff, r0, r1); return; }
    switch (nt) {
        case 1: gu_rows_nt<1, false>(q4, row, up_off, n, act, ff, r0, r1); break;
        case 2: gu_rows_nt<2, false>(q4, row, up_off, n, act, ff, r0, r1); break;
        case 3: gu_rows_nt<3, false>(q4, row, up_off, n, act, ff, r0, r1); break;
        default: gu_rows_nt<4, false>(q4, row, up_off, n, act, ff, r0, r1); break;
    }
}

}  // namespace strata::kernels::cpu
