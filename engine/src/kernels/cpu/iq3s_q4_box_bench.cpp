// iq3s_q4.cpp - IQ3_S -> Q4-like repack microbenchmark (PC and Zen 3 box).  Single file, no dependencies.
//
// Build (PC, MSVC x64 developer prompt):   cl /O2 /arch:AVX2 /EHsc /std:c++17 iq3s_q4.cpp
// Build (g++, box or MinGW):               g++ -O3 -std=c++17 -mavx2 -mfma -mf16c -pthread iq3s_q4.cpp -o iq3s_q4
//
// What it measures: the engine's IQ3_S AVX2 gate/up row kernel (iq_avx2.cpp Fmt32<21> / Fmt32<121> + iq_avx2_rows.inl row_dot,
// copied here, plain AVX2 path) against two Q4-like layouts of the SAME weights:
//   A  (136 B / 256 values)  signed-activation form: nibble c = (v+15)/2, the engine's q8_K activations, the offset removed by a
//                            precomputed per-token correction (-15 * pair sums of the activation).  Lane-for-lane the same int32 sums
//                            as the IQ3_S kernel, so the same float bits.
//   B  (144 B / 256 values)  unsigned-activation form: activation (a ^ 0x80) as the unsigned maddubs operand, weight v = 2c-15 as the
//                            signed one, the offset 128*sum(sc*v) stored per block.  The integer total is equal; the lane
//                            distribution of the int32 sums (hence the float rounding) differs.
// plus a ggml-style Q4_0 / q8_0 AVX2 kernel (18 B / 32 values) as a speed-of-light reference for the layout.
//
// The IQ3_S weights are exactly sign * (odd 1..15) per element (iq3s_grid bytes, sign bit), so c = (v+15)/2 is a 4-bit code and
// the dot product is the same integer.  See main(): --help.
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>
#ifdef _MSC_VER
#include <malloc.h>
static void* xalloc(size_t n) { return _aligned_malloc((n + 63) & ~(size_t) 63, 64); }
static void xfree(void* p) { _aligned_free(p); }
#define FSEEK64 _fseeki64
#else
static void* xalloc(size_t n) { return std::aligned_alloc(64, (n + 63) & ~(size_t) 63); }
static void xfree(void* p) { std::free(p); }
#define FSEEK64 fseeko
#endif

// ---------------------------------------------------------------------------------------------------------------- tables
// iq3s_grid: ggml-common.h (strata-ggml), 512 x 4 bytes, each byte an odd value 1..15
static const uint32_t iq3s_grid[512] = {
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
};
static const uint8_t kmask_iq2xs[8] = {1, 2, 4, 8, 16, 32, 64, 128};

struct block_iq3_s {            // 110 B, ggml
    uint16_t d;
    uint8_t qs[64];
    uint8_t qh[8];
    uint8_t signs[32];
    uint8_t scales[4];
};
static_assert(sizeof(block_iq3_s) == 110, "block_iq3_s");

struct Q8K { float d; int8_t qs[256]; int16_t bsums[16]; };           // ggml block_q8_K
struct alignas(32) ActA { float d; int8_t qs[256]; int16_t corr[8][16]; };   // + -15 * pair sums, per 32-value chunk
struct alignas(32) ActB { float d; uint8_t qs[256]; };                // a ^ 0x80 = a + 128
struct Q80 { float d; int8_t qs[32]; };

static constexpr int BA = 136, BB = 144;   // bytes per 256 values of layouts A and B

alignas(32) static int16_t s32tab[16][16];
static uint64_t hi_spread3[256];
static void init_tables() {
    for (int s = 0; s < 16; ++s)
        for (int l = 0; l < 16; ++l) s32tab[s][l] = (int16_t) (2 * s + 1);
    for (int h = 0; h < 256; ++h) {
        uint64_t r = 0;
        for (int k = 0; k < 8; ++k) r |= (uint64_t) ((h >> k) & 1) << (8 * k);
        hi_spread3[h] = r;
    }
}

static inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }
static inline uint32_t ld32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
static inline uint64_t ld64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
static inline float hsum8(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// ---------------------------------------------------------------------------------------------------------------- reference
// ggml dequantize_row_iq3_s, integer form: v[256] = signed grid bytes, sc[8] = 2*s+1 per 32-value chunk
static void unpack_iq3s(const block_iq3_s& b, int8_t* v, int* sc) {
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint8_t* qs = b.qs + 8 * ib32;
        const uint8_t qh = b.qh[ib32];
        const uint8_t* sg = b.signs + 4 * ib32;
        for (int l = 0; l < 4; ++l) {
            const uint32_t g1 = iq3s_grid[qs[2 * l + 0] | ((qh << (8 - 2 * l)) & 256)];
            const uint32_t g2 = iq3s_grid[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)];
            for (int j = 0; j < 4; ++j) {
                v[32 * ib32 + 8 * l + j] = (int8_t) (((g1 >> (8 * j)) & 255) * ((sg[l] & kmask_iq2xs[j]) ? -1 : 1));
                v[32 * ib32 + 8 * l + j + 4] = (int8_t) (((g2 >> (8 * j)) & 255) * ((sg[l] & kmask_iq2xs[j + 4]) ? -1 : 1));
            }
        }
        sc[ib32] = 1 + 2 * ((b.scales[ib32 / 2] >> (4 * (ib32 & 1))) & 0xf);
    }
}

// per-lane int32 sums the AVX2 kernel forms: lane l = sum over the 8 chunks of sc * (4 products of values 4l..4l+3)
static void ref_lanes(const block_iq3_s& b, const int8_t* a, int32_t* lanes) {
    int8_t v[256];
    int sc[8];
    unpack_iq3s(b, v, sc);
    for (int l = 0; l < 8; ++l) lanes[l] = 0;
    for (int c = 0; c < 8; ++c)
        for (int p = 0; p < 32; ++p) lanes[p / 4] += sc[c] * (int) v[32 * c + p] * (int) a[32 * c + p];
}

// ---------------------------------------------------------------------------------------------------------------- repack
static void repack_AB(const block_iq3_s& b, uint8_t* oa, uint8_t* ob) {
    int8_t v[256];
    int sc[8];
    unpack_iq3s(b, v, sc);
    std::memset(oa, 0, BA);
    std::memset(ob, 0, BB);
    for (int j = 0; j < 4; ++j)
        for (int p = 0; p < 32; ++p) {
            const int c0 = (v[64 * j + p] + 15) / 2, c1 = (v[64 * j + 32 + p] + 15) / 2;   // 0..15
            oa[32 * j + p] = (uint8_t) (c0 | (c1 << 4));
            ob[32 * j + p] = oa[32 * j + p];
        }
    std::memcpy(oa + 128, &b.d, 2);
    std::memcpy(oa + 130, b.scales, 4);
    std::memcpy(ob + 128, &b.d, 2);
    std::memcpy(ob + 130, b.scales, 4);
    int32_t corr = 0;
    for (int c = 0; c < 8; ++c) {
        int s = 0;
        for (int p = 0; p < 32; ++p) s += v[32 * c + p];
        corr += sc[c] * s;
    }
    corr *= 128;
    std::memcpy(ob + 136, &corr, 4);
}

// ---------------------------------------------------------------------------------------------------------------- activations
static void quant_q8k(const float* x, Q8K* y, int n) {
    for (int i = 0; i < n / 256; ++i, x += 256) {
        float amax = 0;
        for (int k = 0; k < 256; ++k) amax = std::max(amax, std::fabs(x[k]));
        const float is = amax > 0 ? 127.f / amax : 0.f;
        y[i].d = amax > 0 ? amax / 127.f : 0.f;
        for (int k = 0; k < 256; ++k) y[i].qs[k] = (int8_t) std::max(-127, std::min(127, (int) std::lrintf(x[k] * is)));
        for (int k = 0; k < 16; ++k) {
            int s = 0;
            for (int m = 0; m < 16; ++m) s += y[i].qs[16 * k + m];
            y[i].bsums[k] = (int16_t) s;
        }
    }
}
static void prep_A(const Q8K* y, ActA* o, int nb) {
    for (int i = 0; i < nb; ++i) {
        o[i].d = y[i].d;
        std::memcpy(o[i].qs, y[i].qs, 256);
        for (int c = 0; c < 8; ++c)
            for (int k = 0; k < 16; ++k) o[i].corr[c][k] = (int16_t) (-15 * (y[i].qs[32 * c + 2 * k] + y[i].qs[32 * c + 2 * k + 1]));
    }
}
static void prep_B(const Q8K* y, ActB* o, int nb) {
    for (int i = 0; i < nb; ++i) {
        o[i].d = y[i].d;
        for (int k = 0; k < 256; ++k) o[i].qs[k] = (uint8_t) (y[i].qs[k] ^ 0x80);
    }
}
static void quant_q80(const float* x, Q80* y, int n) {
    for (int i = 0; i < n / 32; ++i, x += 32) {
        float amax = 0;
        for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(x[k]));
        const float is = amax > 0 ? 127.f / amax : 0.f;
        y[i].d = amax > 0 ? amax / 127.f : 0.f;
        for (int k = 0; k < 32; ++k) y[i].qs[k] = (int8_t) std::max(-127, std::min(127, (int) std::lrintf(x[k] * is)));
    }
}

// ---------------------------------------------------------------------------------------------------------------- the engine's IQ3_S kernel (copy)
static inline __m256i sgn_vec_at(const uint8_t* p) {
    const __m256i bits = _mm256_shuffle_epi8(_mm256_set1_epi32((int) ld32(p)),
                                             _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                                                              2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3));
    const __m256i sel = _mm256_setr_epi8(1, 2, 4, 8, 16, 32, 64, (char) 0x80, 1, 2, 4, 8, 16, 32, 64, (char) 0x80,
                                         1, 2, 4, 8, 16, 32, 64, (char) 0x80, 1, 2, 4, 8, 16, 32, 64, (char) 0x80);
    const __m256i nz = _mm256_cmpeq_epi8(_mm256_and_si256(bits, sel), sel);
    return _mm256_or_si256(nz, _mm256_set1_epi8(1));
}
static inline __m256i sgn_half(const uint8_t* m8, int half) {
    const __m256i sb = _mm256_shuffle_epi8(
        _mm256_set1_epi64x((long long) ld64(m8)),
        half ? _mm256_setr_epi8(4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7)
             : _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3));
    const __m256i sel = _mm256_set1_epi64x((long long) 0x8040201008040201ull);
    return _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(sb, sel), sel), _mm256_set1_epi8(1));
}
static inline void dec21(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
    const uint8_t* q = b + 2 + 16 * j + 8 * half;
    const uint32_t h = b[66 + 2 * j + half];
    alignas(16) uint16_t sp[8];
    _mm_storeu_si128((__m128i*) sp, _mm_unpacklo_epi8(_mm_cvtsi64_si128((long long) ld64(q)), _mm_cvtsi64_si128((long long) hi_spread3[h])));
#define G3(k) (int) iq3s_grid[sp[k]]
    g = _mm256_set_epi32(G3(7), G3(6), G3(5), G3(4), G3(3), G3(2), G3(1), G3(0));
#undef G3
    sgn = sgn_vec_at(b + 74 + 8 * j + 4 * half);
    const uint8_t s = b[106 + j];
    sc = _mm256_load_si256((const __m256i*) s32tab[half ? s >> 4 : s & 15]);
}
static inline void dec121(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
    const uint8_t* q = b + 2 + 16 * j + 8 * half;
    const uint32_t h = b[66 + 2 * j + half];
    const __m256i lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) q));
    const __m256i hb = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32((int) h), _mm256_setr_epi32(8, 7, 6, 5, 4, 3, 2, 1)), _mm256_set1_epi32(0x100));
    g = _mm256_i32gather_epi32((const int*) iq3s_grid, _mm256_or_si256(lo, hb), 4);
    sgn = sgn_half(b + 74 + 8 * j, half);
    const uint8_t s = b[106 + j];
    sc = _mm256_set1_epi16((short) (half ? 2 * (s >> 4) + 1 : 2 * (s & 15) + 1));
}
static inline __m256i madd_add(__m256i acc, __m256i p16, __m256i sc) { return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, sc)); }
static const int PF = 2048;
static inline void rows_ahead(const uint8_t* blk) {
    _mm_prefetch((const char*) blk + PF, _MM_HINT_T0);
    _mm_prefetch((const char*) blk + PF + 64, _MM_HINT_T0);
}

template <bool G>
static inline __m256i blk_old(const uint8_t* blk, const Q8K* y) {   // the int32 lanes of one block, one token
    __m256i acc = _mm256_setzero_si256();
    for (int j = 0; j < 4; ++j)
        for (int half = 0; half < 2; ++half) {
            __m256i g, sgn, sc;
            if (G) dec121(blk, j, half, g, sgn, sc); else dec21(blk, j, half, g, sgn, sc);
            const __m256i yv = _mm256_loadu_si256((const __m256i*) (y->qs + 64 * j + 32 * half));
            acc = madd_add(acc, _mm256_maddubs_epi16(g, _mm256_sign_epi8(yv, sgn)), sc);
        }
    return acc;
}

template <int NT, bool G>
static void rows_old_impl(const uint8_t* W, int n, int r0, int r1, const void* const* yy, float* out, size_t os) {
    const int nb = n / 256;
    const size_t rowb = (size_t) nb * 110;
    const Q8K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const Q8K*) yy[t];
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = W + (size_t) r * rowb;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t) i * 110;
            rows_ahead(blk);
            __m256i acci[NT];
            for (int t = 0; t < NT; ++t) acci[t] = _mm256_setzero_si256();
            for (int j = 0; j < 4; ++j)
                for (int half = 0; half < 2; ++half) {
                    __m256i g, sgn, sc;
                    if (G) dec121(blk, j, half, g, sgn, sc); else dec21(blk, j, half, g, sgn, sc);
                    for (int t = 0; t < NT; ++t) {
                        const __m256i yv = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 64 * j + 32 * half));
                        acci[t] = madd_add(acci[t], _mm256_maddubs_epi16(g, _mm256_sign_epi8(yv, sgn)), sc);
                    }
                }
            const float dx = h2f((uint16_t) (blk[0] | (blk[1] << 8))) * 1.0f;
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(acci[t]), accf[t]);
        }
        for (int t = 0; t < NT; ++t) out[t * os + r] = hsum8(accf[t]);
    }
}
template <int NT> static void rows_old21(const uint8_t* W, int n, int r0, int r1, const void* const* y, float* o, size_t os) { rows_old_impl<NT, false>(W, n, r0, r1, y, o, os); }
template <int NT> static void rows_old121(const uint8_t* W, int n, int r0, int r1, const void* const* y, float* o, size_t os) { rows_old_impl<NT, true>(W, n, r0, r1, y, o, os); }

// ---------------------------------------------------------------------------------------------------------------- the Q4-like kernels
// nibble byte p of 32-byte group j: low nibble = value 64j+p, high nibble = value 64j+32+p (two 32-value chunks per 32-byte load).
// 2*c from a 16-bit shift and mask: low (x<<1)&0x1e, high (x>>3)&0x1e.
static inline void dec_c2(const uint8_t* blk, int j, __m256i& lo2, __m256i& hi2) {
    const __m256i x = _mm256_loadu_si256((const __m256i*) (blk + 32 * j));
    const __m256i m = _mm256_set1_epi8(0x1e);
    lo2 = _mm256_and_si256(_mm256_slli_epi16(x, 1), m);
    hi2 = _mm256_and_si256(_mm256_srli_epi16(x, 3), m);
}
static inline void dec_sc(const uint8_t* blk, int j, __m256i& s0, __m256i& s1) {
    const uint8_t s = blk[130 + j];
    s0 = _mm256_load_si256((const __m256i*) s32tab[s & 15]);
    s1 = _mm256_load_si256((const __m256i*) s32tab[s >> 4]);
}

static inline __m256i blk_A(const uint8_t* blk, const ActA* y) {
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    for (int j = 0; j < 4; ++j) {
        __m256i c0, c1, s0, s1;
        dec_c2(blk, j, c0, c1);
        dec_sc(blk, j, s0, s1);
        const __m256i y0 = _mm256_loadu_si256((const __m256i*) (y->qs + 64 * j)), y1 = _mm256_loadu_si256((const __m256i*) (y->qs + 64 * j + 32));
        const __m256i k0 = _mm256_load_si256((const __m256i*) y->corr[2 * j]), k1 = _mm256_load_si256((const __m256i*) y->corr[2 * j + 1]);
        a0 = madd_add(a0, _mm256_add_epi16(_mm256_maddubs_epi16(c0, y0), k0), s0);
        a1 = madd_add(a1, _mm256_add_epi16(_mm256_maddubs_epi16(c1, y1), k1), s1);
    }
    return _mm256_add_epi32(a0, a1);
}
static inline __m256i corr_vec(const uint8_t* blk) {
    int32_t c;
    std::memcpy(&c, blk + 136, 4);
    return _mm256_inserti128_si256(_mm256_setzero_si256(), _mm_cvtsi32_si128(c), 0);
}
static inline __m256i blk_B(const uint8_t* blk, const ActB* y) {
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    const __m256i f = _mm256_set1_epi8(15);
    for (int j = 0; j < 4; ++j) {
        __m256i c0, c1, s0, s1;
        dec_c2(blk, j, c0, c1);
        c0 = _mm256_sub_epi8(c0, f);
        c1 = _mm256_sub_epi8(c1, f);
        dec_sc(blk, j, s0, s1);
        const __m256i y0 = _mm256_loadu_si256((const __m256i*) (y->qs + 64 * j)), y1 = _mm256_loadu_si256((const __m256i*) (y->qs + 64 * j + 32));
        a0 = madd_add(a0, _mm256_maddubs_epi16(y0, c0), s0);
        a1 = madd_add(a1, _mm256_maddubs_epi16(y1, c1), s1);
    }
    return _mm256_sub_epi32(_mm256_add_epi32(a0, a1), corr_vec(blk));
}

template <int NT>
static void rows_A(const uint8_t* W, int n, int r0, int r1, const void* const* yy, float* out, size_t os) {
    const int nb = n / 256;
    const size_t rowb = (size_t) nb * BA;
    const ActA* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const ActA*) yy[t];
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = W + (size_t) r * rowb;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t) i * BA;
            rows_ahead(blk);
            __m256i a0[NT], a1[NT];
            for (int t = 0; t < NT; ++t) a0[t] = a1[t] = _mm256_setzero_si256();
            for (int j = 0; j < 4; ++j) {
                __m256i c0, c1, s0, s1;
                dec_c2(blk, j, c0, c1);
                dec_sc(blk, j, s0, s1);
                for (int t = 0; t < NT; ++t) {
                    const __m256i y0 = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 64 * j)), y1 = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 64 * j + 32));
                    const __m256i k0 = _mm256_load_si256((const __m256i*) y[t][i].corr[2 * j]), k1 = _mm256_load_si256((const __m256i*) y[t][i].corr[2 * j + 1]);
                    a0[t] = madd_add(a0[t], _mm256_add_epi16(_mm256_maddubs_epi16(c0, y0), k0), s0);
                    a1[t] = madd_add(a1[t], _mm256_add_epi16(_mm256_maddubs_epi16(c1, y1), k1), s1);
                }
            }
            const float dx = h2f((uint16_t) (blk[128] | (blk[129] << 8)));
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(_mm256_add_epi32(a0[t], a1[t])), accf[t]);
        }
        for (int t = 0; t < NT; ++t) out[t * os + r] = hsum8(accf[t]);
    }
}

template <int NT>
static void rows_B(const uint8_t* W, int n, int r0, int r1, const void* const* yy, float* out, size_t os) {
    const int nb = n / 256;
    const size_t rowb = (size_t) nb * BB;
    const ActB* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const ActB*) yy[t];
    const __m256i f = _mm256_set1_epi8(15);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = W + (size_t) r * rowb;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t) i * BB;
            rows_ahead(blk);
            __m256i a0[NT], a1[NT];
            for (int t = 0; t < NT; ++t) a0[t] = a1[t] = _mm256_setzero_si256();
            for (int j = 0; j < 4; ++j) {
                __m256i c0, c1, s0, s1;
                dec_c2(blk, j, c0, c1);
                c0 = _mm256_sub_epi8(c0, f);
                c1 = _mm256_sub_epi8(c1, f);
                dec_sc(blk, j, s0, s1);
                for (int t = 0; t < NT; ++t) {
                    const __m256i y0 = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 64 * j)), y1 = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 64 * j + 32));
                    a0[t] = madd_add(a0[t], _mm256_maddubs_epi16(y0, c0), s0);
                    a1[t] = madd_add(a1[t], _mm256_maddubs_epi16(y1, c1), s1);
                }
            }
            const __m256i cv = corr_vec(blk);
            const float dx = h2f((uint16_t) (blk[128] | (blk[129] << 8)));
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_add_epi32(a0[t], a1[t]), cv)), accf[t]);
        }
        for (int t = 0; t < NT; ++t) out[t * os + r] = hsum8(accf[t]);
    }
}


// A2: layout A with NO precomputed correction: the offset term is one more maddubs on the activation (15 * pair sums), subtracted
// from the 2c product.  Same int32 lanes as A and as the IQ3_S kernel; works on the engine's q8_K activations as they are.
static inline __m256i blk_A2(const uint8_t* blk, const Q8K* y) {
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    const __m256i f15 = _mm256_set1_epi8(15);
    for (int j = 0; j < 4; ++j) {
        __m256i c0, c1, s0, s1;
        dec_c2(blk, j, c0, c1);
        dec_sc(blk, j, s0, s1);
        const __m256i y0 = _mm256_loadu_si256((const __m256i*) (y->qs + 64 * j)), y1 = _mm256_loadu_si256((const __m256i*) (y->qs + 64 * j + 32));
        a0 = madd_add(a0, _mm256_sub_epi16(_mm256_maddubs_epi16(c0, y0), _mm256_maddubs_epi16(f15, y0)), s0);
        a1 = madd_add(a1, _mm256_sub_epi16(_mm256_maddubs_epi16(c1, y1), _mm256_maddubs_epi16(f15, y1)), s1);
    }
    return _mm256_add_epi32(a0, a1);
}
template <int NT>
static void rows_A2(const uint8_t* W, int n, int r0, int r1, const void* const* yy, float* out, size_t os) {
    const int nb = n / 256;
    const size_t rowb = (size_t) nb * BA;
    const Q8K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const Q8K*) yy[t];
    const __m256i f15 = _mm256_set1_epi8(15);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = W + (size_t) r * rowb;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t) i * BA;
            rows_ahead(blk);
            __m256i a0[NT], a1[NT];
            for (int t = 0; t < NT; ++t) a0[t] = a1[t] = _mm256_setzero_si256();
            for (int j = 0; j < 4; ++j) {
                __m256i c0, c1, s0, s1;
                dec_c2(blk, j, c0, c1);
                dec_sc(blk, j, s0, s1);
                for (int t = 0; t < NT; ++t) {
                    const __m256i y0 = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 64 * j)), y1 = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 64 * j + 32));
                    a0[t] = madd_add(a0[t], _mm256_sub_epi16(_mm256_maddubs_epi16(c0, y0), _mm256_maddubs_epi16(f15, y0)), s0);
                    a1[t] = madd_add(a1[t], _mm256_sub_epi16(_mm256_maddubs_epi16(c1, y1), _mm256_maddubs_epi16(f15, y1)), s1);
                }
            }
            const float dx = h2f((uint16_t) (blk[128] | (blk[129] << 8)));
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(_mm256_add_epi32(a0[t], a1[t])), accf[t]);
        }
        for (int t = 0; t < NT; ++t) out[t * os + r] = hsum8(accf[t]);
    }
}

// ggml-style Q4_0 x q8_0 (18 B per 32 values): the speed-of-light reference of a plain 4-bit layout (NOT the same weights)
template <int NT>
static void rows_q40(const uint8_t* W, int n, int r0, int r1, const void* const* yy, float* out, size_t os) {
    const int nb = n / 32;
    const size_t rowb = (size_t) nb * 18;
    const Q80* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const Q80*) yy[t];
    const __m128i m4 = _mm_set1_epi8(0xf);
    const __m256i eight = _mm256_set1_epi8(8);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = W + (size_t) r * rowb;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t) i * 18;
            rows_ahead(blk);
            const __m128i x = _mm_loadu_si128((const __m128i*) (blk + 2));
            __m256i q = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(x, m4)), _mm_and_si128(_mm_srli_epi16(x, 4), m4), 1);
            q = _mm256_sub_epi8(q, eight);
            const __m256i aq = _mm256_sign_epi8(q, q);
            const float dw = h2f((uint16_t) (blk[0] | (blk[1] << 8)));
            for (int t = 0; t < NT; ++t) {
                const __m256i yv = _mm256_loadu_si256((const __m256i*) y[t][i].qs);
                const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(aq, _mm256_sign_epi8(yv, q)), _mm256_set1_epi16(1));
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * y[t][i].d), _mm256_cvtepi32_ps(p), accf[t]);
            }
        }
        for (int t = 0; t < NT; ++t) out[t * os + r] = hsum8(accf[t]);
    }
}

// ---------------------------------------------------------------------------------------------------------------- harness
typedef void (*RowFn)(const uint8_t*, int, int, int, const void* const*, float*, size_t);
static const int kNT[4] = {1, 2, 4, 6};
#define FN4(f) {f<1>, f<2>, f<4>, f<6>}
struct Fmt {
    const char* name;
    size_t blk256;       // bytes per 256 values
    int act;             // 0 Q8K, 1 ActA, 2 ActB, 3 Q80
    RowFn fn[4];
    uint8_t* buf = nullptr;
};

struct Acts {
    int n;
    int nt;                       // tokens prepared (6)
    std::vector<Q8K*> q8k;
    std::vector<ActA*> a;
    std::vector<ActB*> b;
    std::vector<Q80*> q80;
};

static std::vector<uint64_t> g_sink(16);

static double run_pass(Fmt& f, Acts& ac, int ntk, int nthreads, int E, int R, int n) {
    const int ti = ntk == 1 ? 0 : ntk == 2 ? 1 : ntk == 4 ? 2 : 3;
    std::vector<const void*> yp(ntk);
    for (int t = 0; t < ntk; ++t) yp[t] = f.act == 0 ? (const void*) ac.q8k[t] : f.act == 1 ? (const void*) ac.a[t] : f.act == 2 ? (const void*) ac.b[t] : (const void*) ac.q80[t];
    const size_t rowb = (size_t) (n / 256) * f.blk256;
    const size_t expb = rowb * R;
    std::atomic<int> go{0};
    std::vector<std::vector<float>> outs(nthreads, std::vector<float>((size_t) 6 * R));
    auto work = [&](int th) {
        const int r0 = (int) ((int64_t) R * th / nthreads), r1 = (int) ((int64_t) R * (th + 1) / nthreads);
        while (go.load() == 0) {}
        for (int e = 0; e < E; ++e) f.fn[ti](f.buf + (size_t) e * expb, n, r0, r1, yp.data(), outs[th].data(), (size_t) R);
        float s = 0;
        for (int i = 0; i < R; ++i) s += outs[th][i];
        g_sink[th] += (uint64_t) std::fabs(s);
    };
    std::vector<std::thread> th;
    for (int t = 1; t < nthreads; ++t) th.emplace_back(work, t);
    const auto t0 = std::chrono::steady_clock::now();
    go.store(1);
    work(0);
    for (auto& t : th) t.join();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

static void fill_random_block(std::mt19937_64& rng, block_iq3_s& b) {
    uint64_t w[14];
    for (auto& x : w) x = rng();
    std::memcpy(&b, w, 110);
    b.d = (uint16_t) ((8 + rng() % 6) << 10 | (rng() & 1023));
}

int main(int argc, char** argv) {
    init_tables();
    int E = 64, R = 1920, n = 2560, reps = 5;   // n = Flash-Next n_embd 2560; 1920 rows = 3 x 640 (gate + up + down rows as 110-byte-block rows) = a 2.1 MB expert
    bool r_set = false;
    std::vector<int> threads = {1, 4};
    const char* real = nullptr;
    long long off = 0, stride = 0;
    bool quick = false, notime = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--real" && i + 3 < argc) { real = argv[++i]; off = std::atoll(argv[++i]); stride = std::atoll(argv[++i]); }
        else if (a == "--experts" && i + 1 < argc) E = std::atoi(argv[++i]);
        else if (a == "--rows" && i + 1 < argc) { R = std::atoi(argv[++i]); r_set = true; }
        else if (a == "--n" && i + 1 < argc) n = std::atoi(argv[++i]);
        else if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) { threads.clear(); for (char* p = std::strtok(argv[++i], ","); p; p = std::strtok(nullptr, ",")) threads.push_back(std::atoi(p)); }
        else if (a == "--quick") quick = true;
        else if (a == "--exact-only") notime = true;
        else {
            std::printf("usage: iq3s_q4 [--real GGUF OFFSET STRIDE] [--experts E=64] [--rows R=1920] [--n N=2560] [--threads 1,4] [--reps K=5] [--quick] [--exact-only]\n"
                        "  synthetic: random IQ3_S blocks; --real: E experts of R rows x n cols of type-21 blocks at OFFSET + e*STRIDE (rows=640, n=2560 for the layer-17 gate: stride 704000)\n");
            return a == "--help" ? 0 : 1;
        }
    }
    if (real && !r_set) R = 640;   // the layer-17 gate matrix: 640 rows x 10 blocks x 110 B = 704000 B = the expert stride
    if (quick) reps = 2;
    const int nb = n / 256;
    const size_t nblk = (size_t) E * R * nb;
    std::printf("iq3s_q4: experts %d rows %d n %d (%zu blocks, %.1f MiB IQ3_S per set)  %s\n", E, R, n, nblk, nblk * 110 / 1048576.0, real ? "REAL blocks" : "synthetic random blocks");

    // ---- weights
    std::vector<block_iq3_s> src(nblk);
    if (real) {
        FILE* fp = std::fopen(real, "rb");
        if (!fp) { std::printf("cannot open %s\n", real); return 2; }
        const size_t eb = (size_t) R * nb * 110;
        for (int e = 0; e < E; ++e) {
            if (FSEEK64(fp, (long long) (off + (long long) e * stride), SEEK_SET) != 0 || std::fread((uint8_t*) src.data() + (size_t) e * eb, 1, eb, fp) != eb) {
                std::printf("short read at expert %d\n", e);
                return 2;
            }
        }
        std::fclose(fp);
    } else {
        std::mt19937_64 rng(12345);
        for (auto& b : src) fill_random_block(rng, b);
    }
    // ---- formats
    Fmt old21{"IQ3_S old (scalar-grid dec)", 110, 0, FN4(rows_old21)};
    Fmt old121{"IQ3_S old (gather dec)", 110, 0, FN4(rows_old121)};
    Fmt fa{"Q4-like A (136 B, lane-exact)", BA, 1, FN4(rows_A)};
    Fmt fb{"Q4-like B (144 B, unsigned act)", BB, 2, FN4(rows_B)};
    Fmt fa2{"Q4-like A2 (136 B, no corr table)", BA, 0, FN4(rows_A2)};
    Fmt q40{"Q4_0 x q8_0 ref (other weights)", 144, 3, FN4(rows_q40)};   // 8 x 18 B per 256 values
    old21.buf = (uint8_t*) xalloc(nblk * 110);
    std::memcpy(old21.buf, src.data(), nblk * 110);
    old121.buf = old21.buf;
    fa.buf = (uint8_t*) xalloc(nblk * BA);
    fb.buf = (uint8_t*) xalloc(nblk * BB);
    fa2.buf = fa.buf;
    const auto tr0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < nblk; ++i) repack_AB(src[i], fa.buf + i * BA, fb.buf + i * BB);
    const double trs = std::chrono::duration<double>(std::chrono::steady_clock::now() - tr0).count();
    std::printf("repack (scalar, both layouts): %.2f us/block\n", trs * 1e6 / nblk);
    q40.buf = (uint8_t*) xalloc(nblk * 144);
    {
        std::mt19937_64 rng(777);
        for (size_t i = 0; i < nblk * 8; ++i) {
            uint8_t* p = q40.buf + i * 18;
            const uint64_t w[3] = {rng(), rng(), rng()};
            std::memcpy(p, w, 18);
            p[0] = (uint8_t) (rng() & 255);
            p[1] = (uint8_t) (0x28 + (rng() & 7));   // f16 d ~ 2^-5..
        }
    }

    // ---- activations: 6 tokens
    Acts ac;
    ac.n = n;
    {
        std::mt19937 rng(99);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (int t = 0; t < 6; ++t) {
            std::vector<float> x(n);
            for (auto& v : x) v = nd(rng) * (1.f + 3.f * (rng() % 50 == 0));
            ac.q8k.push_back((Q8K*) xalloc(sizeof(Q8K) * nb));
            ac.a.push_back((ActA*) xalloc(sizeof(ActA) * nb));
            ac.b.push_back((ActB*) xalloc(sizeof(ActB) * nb));
            ac.q80.push_back((Q80*) xalloc(sizeof(Q80) * (n / 32)));
            quant_q8k(x.data(), ac.q8k[t], n);
            prep_A(ac.q8k[t], ac.a[t], nb);
            prep_B(ac.q8k[t], ac.b[t], nb);
            quant_q80(x.data(), ac.q80[t], n);
        }
    }

    // ================================================================ exactness
    std::printf("\n== exactness ==\n");
    {
        // (1) integer lanes, one block, one token: scalar reference vs old kernel (both decodes) vs A (lane-wise) vs B (total, lane-wise too if equal)
        std::mt19937_64 rng(2024);
        long long bad_old = 0, bad_old121 = 0, bad_A = 0, bad_Btot = 0, bad_Blane = 0, bad_A2 = 0, tot = 0;
        for (int it = 0; it < 200000; ++it) {
            block_iq3_s b;
            fill_random_block(rng, b);
            if (it % 5 == 1) {   // stress: max grid values, max scale, signs random
                for (int k = 0; k < 64; ++k) b.qs[k] = 0xFF;
                std::memset(b.qh, 0xFF, 8);
                std::memset(b.scales, 0xFF, 4);
            }
            if (it % 5 == 2) {   // stress: all negative sign
                std::memset(b.signs, 0xFF, 32);
                std::memset(b.scales, 0xFF, 4);
                for (int k = 0; k < 64; ++k) b.qs[k] = 0xFF;
                std::memset(b.qh, 0xFF, 8);
            }
            Q8K y;
            for (int k = 0; k < 256; ++k) y.qs[k] = (int8_t) ((it % 5 == 2 || it % 5 == 1) ? (it & 8 ? 127 : -127) : (int) (rng() % 255) - 127);
            y.d = 0.01f;
            ActA ya;
            ActB yb;
            prep_A(&y, &ya, 1);
            prep_B(&y, &yb, 1);
            uint8_t oa[BA], ob[BB];
            repack_AB(b, oa, ob);
            int32_t ref[8], lo[8], lo121[8], la[8], lb[8], la2[8];
            ref_lanes(b, y.qs, ref);
            _mm256_storeu_si256((__m256i*) lo, blk_old<false>((const uint8_t*) &b, &y));
            _mm256_storeu_si256((__m256i*) lo121, blk_old<true>((const uint8_t*) &b, &y));
            _mm256_storeu_si256((__m256i*) la, blk_A(oa, &ya));
            _mm256_storeu_si256((__m256i*) lb, blk_B(ob, &yb));
            _mm256_storeu_si256((__m256i*) la2, blk_A2(oa, &y));
            bad_A2 += std::memcmp(ref, la2, 32) != 0;
            long long ts = 0, tb = 0, tr = 0;
            for (int l = 0; l < 8; ++l) { tr += ref[l]; tb += lb[l]; ts += la[l]; }
            bad_old += std::memcmp(ref, lo, 32) != 0;
            bad_old121 += std::memcmp(ref, lo121, 32) != 0;
            bad_A += std::memcmp(ref, la, 32) != 0;
            bad_Btot += tb != tr;
            bad_Blane += std::memcmp(ref, lb, 32) != 0;
            ++tot;
        }
        std::printf("integer lanes, %lld random + stress blocks (1 token each): ref!=old(scalar dec) %lld, ref!=old(gather dec) %lld, ref!=A(lane-wise) %lld, ref!=A2(lane-wise) %lld, ref!=B(total) %lld, B lane-wise differs from ref in %lld blocks\n",
                    tot, bad_old, bad_old121, bad_A, bad_A2, bad_Btot, bad_Blane);
    }
    {
        // (2) float rows: every token count, old vs A (bit compare) vs B (difference)
        const int Et = std::min(E, 4);
        const size_t rowsT = (size_t) Et * R;
        const size_t expbOld = (size_t) nb * 110 * R;
        (void) expbOld;
        const int tcount[4] = {1, 2, 4, 6};
        for (int ti = 0; ti < 4; ++ti) {
            const int ntk = tcount[ti];
            std::vector<const void*> yq(ntk), ya(ntk), yb(ntk);
            for (int t = 0; t < ntk; ++t) { yq[t] = ac.q8k[t]; ya[t] = ac.a[t]; yb[t] = ac.b[t]; }
            std::vector<float> o0((size_t) ntk * rowsT), o1((size_t) ntk * rowsT), oA((size_t) ntk * rowsT), oB((size_t) ntk * rowsT), oA2((size_t) ntk * rowsT);
            old21.fn[ti](old21.buf, n, 0, (int) rowsT, yq.data(), o0.data(), rowsT);
            old121.fn[ti](old121.buf, n, 0, (int) rowsT, yq.data(), o1.data(), rowsT);
            fa.fn[ti](fa.buf, n, 0, (int) rowsT, ya.data(), oA.data(), rowsT);
            fb.fn[ti](fb.buf, n, 0, (int) rowsT, yb.data(), oB.data(), rowsT);
            fa2.fn[ti](fa2.buf, n, 0, (int) rowsT, yq.data(), oA2.data(), rowsT);
            size_t m1 = 0, mA = 0, mB = 0, mA2 = 0;
            double maxabs = 0, maxrel = 0, maxref = 0;
            for (size_t i = 0; i < o0.size(); ++i) {
                m1 += std::memcmp(&o0[i], &o1[i], 4) != 0;
                mA2 += std::memcmp(&o0[i], &oA2[i], 4) != 0;
                mA += std::memcmp(&o0[i], &oA[i], 4) != 0;
                mB += std::memcmp(&o0[i], &oB[i], 4) != 0;
                const double d = std::fabs((double) oB[i] - o0[i]);
                maxabs = std::max(maxabs, d);
                maxref = std::max(maxref, (double) std::fabs(o0[i]));
                if (o0[i] != 0) maxrel = std::max(maxrel, d / std::fabs((double) o0[i]));
            }
            std::printf("float rows, %d token(s), %zu values: old(gather) != old(scalar) in %zu; A != old in %zu (bit-for-bit %s); A2 != old in %zu; B != old in %zu, max abs %.3g, max rel %.3g (|result| max %.3g)\n",
                        ntk, o0.size(), m1, mA, mA == 0 ? "YES" : "NO", mA2, mB, maxabs, maxrel, maxref);
        }
    }
    if (notime) return 0;

    // ================================================================ timing
    std::printf("\n== timing (indicative; this machine, other load on it): %d experts x %d rows, n=%d; min of %d passes; set cold (%.0f MiB IQ3_S) ==\n",
                E, R, n, reps, nblk * 110 / 1048576.0);
    std::printf("%-34s %3s %3s %9s %9s %11s %11s %8s\n", "kernel", "tok", "thr", "ms/pass", "us/blkrow", "GB/s own", "GB/s src", "x vs old");
    Fmt* fm[6] = {&old21, &old121, &fa, &fb, &fa2, &q40};
    for (int nt : threads)
        for (int ti = 0; ti < 4; ++ti) {
            const int ntk = kNT[ti];
            double best_old = 1e30;
            std::vector<double> tm(6);
            for (int k = 0; k < 6; ++k) {
                double best = 1e30;
                run_pass(*fm[k], ac, ntk, nt, E, R, n);   // warm (first touch, caches in whatever state)
                for (int r = 0; r < reps; ++r) best = std::min(best, run_pass(*fm[k], ac, ntk, nt, E, R, n));
                tm[k] = best;
            }
            best_old = std::min(tm[0], tm[1]);
            for (int k = 0; k < 6; ++k) {
                const double blkrows = (double) E * R * nb;                     // 256-value block-rows per pass
                const double own = blkrows * fm[k]->blk256 / tm[k] / 1e9;
                const double srcb = blkrows * 110 / tm[k] / 1e9;
                std::printf("%-34s %3d %3d %9.2f %9.4f %11.2f %11.2f %8.2f\n", fm[k]->name, ntk, nt, tm[k] * 1e3, tm[k] * 1e6 / blkrows * nt, own, srcb, best_old / tm[k]);
            }
            std::printf("\n");
        }
    std::printf("us/blkrow = thread-microseconds per 256-value block-row (all threads' time / block-rows); GB/s src = IQ3_S-equivalent 110 B per block-row; 'x vs old' = best old / this.\n");
    std::printf("sink %llu\n", (unsigned long long) (g_sink[0] + g_sink[1] + g_sink[2] + g_sink[3]));
    return 0;
}
