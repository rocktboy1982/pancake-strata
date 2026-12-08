#pragma once
// Q3_K weight decode of the RDNA3 wave32 GEMV (src/kernels/cuda/rdna_mmvq.cu, rdna_kq_kernel<11, NC>), written once for the
// device and for the host test (tests/core/rdna_q3k_decode_test.cpp), which checks it against the quant layer's
// dequant_row for random blocks.  Pure integer arithmetic on 32-bit words, no device builtins.
//
// Q3_K block (110 bytes, 256 values, only 2-byte aligned when rows follow each other): hmask[32] | qs[64] | scales[12] | d (fp16).
// Value 32 j + l (group j = 0..7, l = 0..31): h = j / 4, s = j % 4,
//     v = ((qs[32 h + l] >> (2 s)) & 3) - (hmask[l] & (1 << j) ? 0 : 4)        (-4 .. 3)
// times d * (scale(2 j + l / 16) - 32); scale(i) = (i < 8 ? scales[i] & 15 : scales[i - 8] >> 4) | ((scales[8 + i % 4] >> (2 (i / 4))) & 3) << 4.
#include <cstdint>
#if defined(_MSC_VER) && !defined(__clang__)
#include <cstring>
#define STRATA_RQ3K_COPY(d, s_, n) std::memcpy(d, s_, n)
#else
#define STRATA_RQ3K_COPY(d, s_, n) __builtin_memcpy(d, s_, n)   // also in device code
#endif

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_RQ3K_HD __host__ __device__ __forceinline__
#else
#define STRATA_RQ3K_HD inline
#endif

namespace strata::kernels {

/// Four bytes at `p` (2-byte aligned is enough: two 16-bit loads).
STRATA_RQ3K_HD uint32_t rq3k_ld32(const uint8_t* p) {
    uint16_t a, b;
    STRATA_RQ3K_COPY(&a, p, 2);
    STRATA_RQ3K_COPY(&b, p + 2, 2);
    return (uint32_t) a | ((uint32_t) b << 16);
}

/// The four signed weights (-4..3, one per byte) of values 4 i .. 4 i + 3 of the lane's eight: `qs4` = four qs bytes at
/// qs[32 h + l0 + 4 i], `hm4` = four hmask bytes at hmask[l0 + 4 i], group j (s = j % 4).  (x | 0x80..) - 4 per byte cannot
/// borrow across bytes (x <= 7), the xor turns it back into a two's-complement byte.
STRATA_RQ3K_HD uint32_t rq3k_w4(uint32_t qs4, uint32_t hm4, int j) {
    const uint32_t x = ((qs4 >> (2 * (j & 3))) & 0x03030303u) | (((hm4 >> j) & 0x01010101u) << 2);
    return ((x | 0x80808080u) - 0x04040404u) ^ 0x80808080u;
}

/// scale(i) - 32 of the 12 packed scale bytes.
STRATA_RQ3K_HD int rq3k_scale(const uint8_t* sc12, int i) {
    const int lo = i < 8 ? (sc12[i] & 15) : (sc12[i - 8] >> 4);
    const int hi = (sc12[8 + (i & 3)] >> (2 * (i >> 2))) & 3;
    return (lo | (hi << 4)) - 32;
}

// ---- STRATA_RDNA_Q3K_REPACK=1: the decode copy of a dense Q3_K matrix.  The block keeps its field offsets (hmask 0, qs 32, scales 96, d 108) and
// is padded to 112 bytes, so with a 16-byte aligned base every block is 16-byte aligned: qs / hmask words are aligned 32-bit (or 64-bit) loads
// and scales[12] + d + 2 pad bytes are one 128-bit record.  A SECOND copy (the prompt path reads the 110-byte GGUF layout): +112/110 of the matrix.
constexpr int kRq3kBlock = 110;
constexpr int kRq3kRepackStride = 112;
inline void rq3k_repack_block(const uint8_t* src, uint8_t* dst) {
    STRATA_RQ3K_COPY(dst, src, kRq3kBlock);
    dst[110] = 0;
    dst[111] = 0;
}

/// byte k of the 12 packed scale bytes held as three little-endian words
STRATA_RQ3K_HD int rq3k_sbyte(uint32_t s0, uint32_t s1, uint32_t s2, int k) {
    const uint32_t w = k < 4 ? s0 : (k < 8 ? s1 : s2);
    return (int) ((w >> (8 * (k & 3))) & 0xffu);
}
/// scale(i) - 32 from the three scale words (STRATA_RDNA_Q3K_HOIST): the same integer as rq3k_scale on the bytes
STRATA_RQ3K_HD int rq3k_scale_w(uint32_t s0, uint32_t s1, uint32_t s2, int i) {
    const int lo = i < 8 ? (rq3k_sbyte(s0, s1, s2, i) & 15) : (rq3k_sbyte(s0, s1, s2, i - 8) >> 4);
    const int hi = (rq3k_sbyte(s0, s1, s2, 8 + (i & 3)) >> (2 * (i >> 2))) & 3;
    return (lo | (hi << 4)) - 32;
}

// ---- STRATA_RDNA_Q3K=exact: the generic four-warp layout's arithmetic (native_mmvq.cu native_q3_k_mmvq_kernel, q3_q8_dot_impl), lane by lane.
// Generic thread tid = lane + 32 g (g = warp 0..3) owns slice q = tid % 16 of the blocks kbx = tid / 16 + 8 m; per block it forms
//   sumf = 0; for i = 0..3: sumf += d8[i] * (float) (dot4(w_i, u_i) * (scale(isc_i) - 32));   term = d3 * sumf;   tmp[g] += term
// (ascending kbx), then warp 0 adds tmp[1], tmp[2], tmp[3] to its own, then the xor butterfly 16, 8, 4, 2, 1.  One wave32 lane plays all four
// warps of its lane: it takes the blocks kbx = lane / 16 + 2 g' + 8 m, i.e. every block of parity lane / 16, g' = (kbx >> 1) & 3.
// Slice q: h = q >> 3 (value groups 4 h .. 4 h + 3), word q & 7 of the 32 values of each group, scale indices 8 h + ((q & 7) >> 2) + 2 i.
STRATA_RQ3K_HD int rq3k_exact_isc(int q, int i) { return 8 * (q >> 3) + ((q & 7) >> 2) + 2 * i; }
/// the float arithmetic of one (block, slice) term; plain operators on purpose: the generic kernel's source expression, so the compiler's
/// contraction decision is the same in both (the host model is built twice, contracted and not, to say which one the device matches)
STRATA_RQ3K_HD float rq3k_exact_combine(const int dots[4], const int sc[4], const float d8[4], float d3) {
    float sumf = 0.0f;
    for (int i = 0; i < 4; ++i) sumf += d8[i] * (float) (dots[i] * sc[i]);
    return d3 * sumf;
}

}  // namespace strata::kernels
