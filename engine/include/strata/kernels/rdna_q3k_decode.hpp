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

}  // namespace strata::kernels
