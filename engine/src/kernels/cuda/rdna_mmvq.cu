// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/kernels/cuda/rdna_mmvq.cu - RDNA3/RDNA3.5 (gfx1100..gfx1151) Wave32 multi-column decode GEMV & T=8..16 WMMA verify:
//   - rdna_q6k_kernel<NC>: Q6_K x q8_1 decode GEMV (one Wave32 per row, DPP reduction, NC=1..8, sliced for 9..16)
//   - rdna_kq_kernel<FMT, NC>: Q4_K (12), Q5_K (13), IQ4_XS (23), IQ3_S (21) using strata-quant-common.h iq3s_grid, and
//     Q3_K (11, the dense type of the Q2_0 pack; STRATA_RDNA_Q3K=1, default off, decode in strata/kernels/rdna_q3k_decode.hpp)
//   - rdna_q80_wmma_t8_kernel: T=8..16 Q8_0 x q8_1 direct Wave32 INT8 WMMA (__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32)
// Enabled via STRATA_RDNA_Q6K=1 or STRATA_HIP_FAST_DEC=1 on gfx1100..gfx1151 (zero rocWMMA dependency).
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/rdna_q3k_decode.hpp"
#include "strata/kernels/rdna_unr.hpp"
#include "strata/kernels/raw_buffer.hpp"
#include "strata/core/rdna23_opt.hpp"
#include "strata/core/halo_q4.hpp"
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <atomic>
#include "strata/core/dispatch_stats.hpp"

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
#include "strata/kernels/hip_unsloth_wmma.hpp"
#include "strata/kernels/hip_unsloth_dp4a.hpp"
#endif

namespace strata::kernels {

bool rdna_q6k_enabled();
void rdna_rawbuf_test_override(int mode);
bool rdna_q3k_enabled();
bool rdna_q3k_fuse_enabled();
void rdna_q3k_set_config(int mode, int repack, int hoist, int fuse);
bool rdna_q3k_repack_requested();
bool rdna_q3k_repack_enabled();
bool rdna_q3k_repack_eligible(int n_in, int n_out);
size_t rdna_q3k_packed_bytes(int n_in, int n_out);
void rdna_q3k_pack_host(const void* src, void* dst, int n_in, int n_out);
void rdna_q3k_register(const void* gguf_weights, const void* packed);
void rdna_q3k_unregister(const void* gguf_weights);
bool rdna_q6k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q6k_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                    const void* w2, float* y2, int n_out2);
bool rdna_kq_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_kq_mmvq2(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                   const void* w2, float* y2, int n_out2);
bool rdna_q80_wmma_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q80_dpp_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
namespace {

struct Q81 {
    half2 ds;
    int8_t qs[32];
};
struct Q80 {
    half d;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36 && sizeof(Q80) == 34);

constexpr int QK = 256;
constexpr int BB_Q6K = 210;

__device__ __forceinline__ float wsum32(float v) {
#define STRATA_DPP6(val, c) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), c, 0xf, 0xf, false))
    v += STRATA_DPP6(v, 0x161);
    v += STRATA_DPP6(v, 0x162);
    v += STRATA_DPP6(v, 0x164);
    v += STRATA_DPP6(v, 0x168);
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
#undef STRATA_DPP6
    return v;
}

__device__ __forceinline__ uint32_t ld32u(const uint8_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ int dot4_s8(int w, int a, int acc) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, w, true, a, acc, false);
#else
    return __builtin_amdgcn_sdot4(w, a, acc, false);
#endif
}

__device__ __forceinline__ int dot2(int w0, int w1, const int* q, int acc) {
    acc = dot4_s8(w0, q[0], acc);
    return dot4_s8(w1, q[1], acc);
}

// STRATA_HIP_RAW_BUFFER_WEIGHTS (LEADS.md Part L L11, default off, exact): the weight reads of the Q6_K / K-quant kernels through a buffer resource
// descriptor (buffer_load_b32: a 32-bit byte offset from the row's base, no 64-bit address per load, the hardware bounds check) instead of a
// global pointer.  RB = 0: the pointer path, the expressions of the kernels before this change (the instance's code is unchanged); RB = 1: raw
// buffer loads, cache policy none; RB = 2: the same with slc (streaming: the line is not kept for reuse).  The descriptor is the ROW's: base = the row's
// first byte, size = EXACTLY the row's bytes (an offset is always below 2^32 whatever the matrix size; the hardware bound check is real), and every load
// lies inside the block: a sub-dword read takes the dword that holds it and shifts, pulled back to the block's last dword when the block size is not a multiple
// of 4 (Q6_K 210, IQ3_S 110; rawbuf::rb_dword_start).  The first version sized the descriptor row + 4 and read the dword at 208 / 108: 2 bytes past the last
// row of an allocation, a page fault when the allocation ends on a page boundary (kn27rb --time, 2026-12-06).  A block's start rides
// in the instruction's scalar soffset (a loop-uniform value), the lane's place in the block in voffset, so the per-load 64-bit address adds of the
// pointer path are gone.  The
// descriptor words are wave-uniform (a wave is one row): readfirstlane makes them scalar so the load needs no waterfall loop.  Word 3 is the gfx11
// value (rawbuf::kGfx11Word3, unverified until the box parity run): a wrong word shows as zeros in rdna_rawbuf_parity.
template <int RB, int BB>   // BB = the format's block bytes (210, 144, 176, 136, 110): a sub-dword read never leaves the block (rawbuf::rb_dword_start)
struct WRd {
    rawbuf::rb_rsrc_t r;
    __device__ __forceinline__ WRd(const uint8_t* row, int row_bytes) {
        if constexpr (RB != 0) {
            const uint64_t a = (uint64_t) row;
            const int lo = __builtin_amdgcn_readfirstlane((int) (uint32_t) (a & 0xffffffffu));
            const int hi = __builtin_amdgcn_readfirstlane((int) (uint32_t) ((a >> 32) & 0xffffu));
            r = rawbuf::rb_rsrc_t{lo, hi, __builtin_amdgcn_readfirstlane(row_bytes), (int) rawbuf::kGfx11Word3};
        }
    }
    // the dword at byte (soff + voff) of the row: soff = the block's start (wave-uniform loop value, the instruction's SGPR offset), voff = the lane's
    // offset inside the block (a constant or a loop-invariant VGPR); any alignment the unaligned-access mode allows (the pointer path's ld32u has the same)
    __device__ __forceinline__ uint32_t dw(int soff, int voff) const {
        return (uint32_t) rawbuf::strata_rb_load_i32(r, voff, __builtin_amdgcn_readfirstlane(soff), RB == 2 ? rawbuf::kAuxSlc : rawbuf::kAuxNone);
    }
    __device__ __forceinline__ uint32_t u32(const uint8_t* b, int sbo, int off) const {
        if constexpr (RB == 0) return ld32u(b + off);
        else return dw(sbo, off);
    }
    // u8 returns int and u16 uint16_t: the types the pointer path's expressions had (b[i] promotes to int), so the RB = 0 instance compiles to the same code
    __device__ __forceinline__ int u8(const uint8_t* b, int sbo, int off) const {
        if constexpr (RB == 0) return b[off];
        else { const int st = rawbuf::rb_dword_start(off, BB); return (int) rawbuf::rb_byte_of(dw(sbo, st), off, st); }
    }
    __device__ __forceinline__ uint16_t u16(const uint8_t* b, int sbo, int off) const {   // off even
        if constexpr (RB == 0) return *reinterpret_cast<const uint16_t*>(b + off);
        else { const int st = rawbuf::rb_dword_start(off, BB); return (uint16_t) rawbuf::rb_u16_of(dw(sbo, st), off, st); }
    }
    __device__ __forceinline__ __half h16(const uint8_t* b, int sbo, int off) const {
        if constexpr (RB == 0) return *reinterpret_cast<const __half*>(b + off);
        else { const unsigned short v = (unsigned short) u16(b, sbo, off); return *reinterpret_cast<const __half*>(&v); }
    }
    __device__ __forceinline__ half2 h2(const uint8_t* b, int sbo, int off) const {   // off a multiple of 2; a dword read
        if constexpr (RB == 0) return *reinterpret_cast<const half2*>(b + off);
        else { const uint32_t v = dw(sbo, off); return *reinterpret_cast<const half2*>(&v); }
    }
};

template <int NC, int UNR = rdna_unr_default(14, NC), int RB = 0>   // (14 = Q6_K; the table is rdna_unr.hpp, STRATA_RDNA_UNR; RB = STRATA_HIP_RAW_BUFFER_WEIGHTS)
__global__ void __launch_bounds__(256) rdna_q6k_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                       float* __restrict__ y, int n_in, int n_out,
                                                       const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) {
    const int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (w2 != nullptr && row >= n_out) {
        row -= n_out;
        w = w2;
        y = y2;
        n_out = n_out2;
    }
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
    const int ql_off = n * 64 + (qd & 1) * 32 + l;
    const int qh_off = 128 + n * 32 + l;
    const int sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
    const int xb = n * 4 + qd, xi = l >> 2;
    const int hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB_Q6K;
    const WRd<RB, BB_Q6K> wd(wr, nsb * BB_Q6K);
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_Q6K;
        const int sbo = sb * BB_Q6K;
        const uint32_t l0 = wd.u32(b, sbo, ql_off), l1 = wd.u32(b, sbo, ql_off + 4);
        const uint32_t h0 = wd.u32(b, sbo, qh_off), h1 = wd.u32(b, sbo, qh_off + 4);
        const int sc = (int) (int8_t) wd.u8(b, sbo, sc_off);
        const float d = __half2float(wd.h16(b, sbo, 208));
        const uint32_t lo0 = (l0 >> ns) & 0x0f0f0f0fu, lo1 = (l1 >> ns) & 0x0f0f0f0fu;
        const uint32_t hi0 = ((h0 >> hs) & 0x03030303u) << 4, hi1 = ((h1 >> hs) & 0x03030303u) << 4;
        const int w0 = (int) ((((lo0 | hi0) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const int w1 = (int) ((((lo1 | hi1) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const float ds = d * (float) sc;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x + (size_t) c * xs + sb * 8 + xb;
            const int* q = reinterpret_cast<const int*>(xb8->qs) + xi;
            int s = dot4_s8(w0, q[0], 0);
            s = dot4_s8(w1, q[1], s);
            acc[c] = fmaf(ds * __low2float(xb8->ds), (float) s, acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

__device__ __forceinline__ uint32_t iq4_lut4(uint32_t idx) {
    const uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    const uint32_t sel = idx & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(t1, t0, sel), hi = __builtin_amdgcn_perm(t3, t2, sel);
    const uint32_t msk = ((idx >> 3) & 0x01010101u) * 0xFFu;
    return (lo & ~msk) | (hi & msk);
}

__device__ __forceinline__ int neg_by_signbits4(uint32_t g, uint32_t mask4) {
    // mask4 bits 0..3 negate bytes 0..3 of g (each byte in g is small positive magnitude 1..15)
    const uint32_t m0 = (mask4 & 1u) ? 0x000000FFu : 0u;
    const uint32_t m1 = (mask4 & 2u) ? 0x0000FF00u : 0u;
    const uint32_t m2 = (mask4 & 4u) ? 0x00FF0000u : 0u;
    const uint32_t m3 = (mask4 & 8u) ? 0xFF000000u : 0u;
    const uint32_t sg = m0 | m1 | m2 | m3;
    // two's complement per byte without cross-byte borrow (no byte is 0x80)
    const uint32_t a = g ^ sg;
    const uint32_t b = (sg & 0x01010101u);
    return (int) (a + b);
}

template <int FMT> struct KFmt;
template <> struct KFmt<12> { static constexpr int B = 144; };
template <> struct KFmt<13> { static constexpr int B = 176; };
template <> struct KFmt<23> { static constexpr int B = 136; };
template <> struct KFmt<21> { static constexpr int B = 110; };
template <> struct KFmt<11> { static constexpr int B = 110; };

template <int FMT, int NC, int UNR = rdna_unr_default(FMT, NC), int RB = 0>   // RB = STRATA_HIP_RAW_BUFFER_WEIGHTS (never with FMT 11)
__global__ void __launch_bounds__(256) rdna_kq_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                      float* __restrict__ y, int n_in, int n_out,
                                                      const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) {
    constexpr int BB_ = KFmt<FMT>::B;
    const int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    __shared__ uint32_t s_grid[FMT == 21 ? 512 : 1];
    if constexpr (FMT == 21) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) s_grid[i] = iq3s_grid[i];
        __syncthreads();
    }
    if (w2 != nullptr && row >= n_out) {
        row -= n_out;
        w = w2;
        y = y2;
        n_out = n_out2;
    }
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int j = lane >> 2, l0 = (lane & 3) * 8;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB_;
    const WRd<RB, BB_> wd(wr, nsb * BB_);
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_;
        const int sbo = sb * BB_;
        int w0, w1;
        float f1, f2 = 0.0f;
        if constexpr (FMT == 21) {
            const int l = lane & 3;
            if constexpr (RB == 0) {   // the pointer path, verbatim (the instance's code is unchanged)
                const uint8_t* qs = b + 2 + 8 * j + 2 * l;
                const int qh = b[66 + j];
                const uint32_t sg = b[74 + 4 * j + l];
                const uint32_t g1 = s_grid[qs[0] | ((qh << (8 - 2 * l)) & 0x100)];
                const uint32_t g2 = s_grid[qs[1] | ((qh << (7 - 2 * l)) & 0x100)];
                w0 = neg_by_signbits4(g1, sg & 0x0Fu);
                w1 = neg_by_signbits4(g2, (sg >> 4) & 0x0Fu);
                const int sc = (b[106 + j / 2] >> (4 * (j & 1))) & 0x0f;
                f1 = __half2float(*reinterpret_cast<const __half*>(b)) * (float) (1 + 2 * sc);
            } else {
                const int qo = 2 + 8 * j + 2 * l;
                const int qh = wd.u8(b, sbo, 66 + j);
                const uint32_t sg = wd.u8(b, sbo, 74 + 4 * j + l);
                const uint32_t g1 = s_grid[wd.u8(b, sbo, qo) | ((qh << (8 - 2 * l)) & 0x100)];
                const uint32_t g2 = s_grid[wd.u8(b, sbo, qo + 1) | ((qh << (7 - 2 * l)) & 0x100)];
                w0 = neg_by_signbits4(g1, sg & 0x0Fu);
                w1 = neg_by_signbits4(g2, (sg >> 4) & 0x0Fu);
                const int sc = (wd.u8(b, sbo, 106 + j / 2) >> (4 * (j & 1))) & 0x0f;
                f1 = __half2float(wd.h16(b, sbo, 0)) * (float) (1 + 2 * sc);
            }
        } else if constexpr (FMT == 11) {
            // Q3_K (STRATA_RDNA_Q3K=1): group j of the super-block, lane's eight values l0..l0+7; byte loads in 16-bit pieces (110-byte stride)
            const uint8_t* qp = b + 32 + 32 * (j >> 2) + l0;
            const uint8_t* hp = b + l0;
            w0 = (int) strata::kernels::rq3k_w4(strata::kernels::rq3k_ld32(qp), strata::kernels::rq3k_ld32(hp), j);
            w1 = (int) strata::kernels::rq3k_w4(strata::kernels::rq3k_ld32(qp + 4), strata::kernels::rq3k_ld32(hp + 4), j);
            f1 = __half2float(*reinterpret_cast<const __half*>(b + 108)) * (float) strata::kernels::rq3k_scale(b + 96, 2 * j + (l0 >> 4));
        } else if constexpr (FMT == 23) {
            const int hl = l0 >= 16 ? 4 : 0;
            if constexpr (RB == 0) {   // the pointer path, verbatim (the instance's code is unchanged)
                const uint32_t q0 = ld32u(b + 8 + 16 * j + (l0 & 15)), q1 = ld32u(b + 8 + 16 * j + (l0 & 15) + 4);
                w0 = (int) iq4_lut4((q0 >> hl) & 0x0f0f0f0fu);
                w1 = (int) iq4_lut4((q1 >> hl) & 0x0f0f0f0fu);
                const uint16_t sh = *reinterpret_cast<const uint16_t*>(b + 2);
                const int ls = ((b[4 + j / 2] >> (4 * (j & 1))) & 0xf) | (((sh >> (2 * j)) & 3) << 4);
                f1 = __half2float(*reinterpret_cast<const __half*>(b)) * (float) (ls - 32);
            } else {
                const uint32_t q0 = wd.u32(b, sbo, 8 + 16 * j + (l0 & 15)), q1 = wd.u32(b, sbo, 8 + 16 * j + (l0 & 15) + 4);
                w0 = (int) iq4_lut4((q0 >> hl) & 0x0f0f0f0fu);
                w1 = (int) iq4_lut4((q1 >> hl) & 0x0f0f0f0fu);
                const uint16_t sh = wd.u16(b, sbo, 2);
                const int ls = ((wd.u8(b, sbo, 4 + j / 2) >> (4 * (j & 1))) & 0xf) | (((sh >> (2 * j)) & 3) << 4);
                f1 = __half2float(wd.h16(b, sbo, 0)) * (float) (ls - 32);
            }
        } else {
            const int qo = (FMT == 12 ? 16 : 48) + (j >> 1) * 32 + l0, ns = 4 * (j & 1);
            uint32_t v0 = (wd.u32(b, sbo, qo) >> ns) & 0x0f0f0f0fu, v1 = (wd.u32(b, sbo, qo + 4) >> ns) & 0x0f0f0f0fu;
            if constexpr (FMT == 13) {
                v0 |= ((wd.u32(b, sbo, 16 + l0) >> j) & 0x01010101u) << 4;
                v1 |= ((wd.u32(b, sbo, 16 + l0 + 4) >> j) & 0x01010101u) << 4;
            }
            w0 = (int) v0;
            w1 = (int) v1;
            const uint32_t s0 = wd.u32(b, sbo, 4), s1 = wd.u32(b, sbo, 8), s2 = wd.u32(b, sbo, 12);
            auto sb8 = [&](int k) -> int {
                const uint32_t wd = k < 4 ? s0 : (k < 8 ? s1 : s2);
                return (int) ((wd >> (8 * (k & 3))) & 0xffu);
            };
            int sc, m;
            if (j < 4) { sc = sb8(j) & 63; m = sb8(j + 4) & 63; }
            else { sc = (sb8(j + 4) & 0xF) | ((sb8(j - 4) >> 6) << 4); m = (sb8(j + 4) >> 4) | ((sb8(j) >> 6) << 4); }
            const float2 dm = __half22float2(wd.h2(b, sbo, 0));
            f1 = dm.x * (float) sc;
            f2 = dm.y * (float) m;
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x + (size_t) c * xs + sb * 8 + j;
            const int* q = reinterpret_cast<const int*>(xb8->qs) + (l0 >> 2);
            const float d8 = __low2float(xb8->ds);
            const int s1 = dot2(w0, w1, q, 0);
            if constexpr (FMT == 23 || FMT == 21 || FMT == 11) {
                acc[c] = fmaf(d8 * f1, (float) s1, acc[c]);
            } else {
                const int s2 = dot2(0x01010101, 0x01010101, q, 0);
                acc[c] = fmaf(d8, f1 * (float) s1 - f2 * (float) s2, acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

// STRATA_RDNA_KQ_MAXCOLS=N (pancake 82687a7bd / b9b34ca1e, ledger T-079..T-081, T-372, T-699; ported at owner order despite
// verdict NO DIFFERENCE at origin, default off): the widest column count one K-quant launch takes.  8 (the default, and any value
// below 8 or above 16) is the chunked behaviour of this tree: 9..16 columns run as launches of 8 and the rest.  9..16 selects the
// dedicated kernels with that many columns in one launch (the old line's default, A/B knob there).
inline int rdna_kq_maxcols() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_RDNA_KQ_MAXCOLS");
        const int n = e != nullptr ? std::atoi(e) : 8;
        return n >= 9 && n <= 16 ? n : 8;
    }();
    return v;
}

// STRATA_RDNA_UNR=1 / 2 / 4 / 8 (default off, read once): launches of up to 8 columns run the kernel with that unroll count (rdna_unr.hpp); 0 = the tree's counts.
// Exact: the K loop's FMA chain is not reordered (see rdna_unr.hpp); the instances of the default counts are untouched.
std::atomic<int> g_unr_test{-1};
inline int rdna_unr_override() {
    const int t = g_unr_test.load(std::memory_order_relaxed);
    if (t >= 0) return rdna_unr_valid(t) ? t : 0;
    static const int v = [] {
        const char* e = std::getenv("STRATA_RDNA_UNR");
        const int n = e != nullptr ? std::atoi(e) : 0;
        if (rdna_unr_valid(n)) std::fprintf(stderr, "strata: RDNA dense GEMV unroll %d on (STRATA_RDNA_UNR=%d, up to 8 columns)\n", n, n);
        return rdna_unr_valid(n) ? n : 0;
    }();
    return v;
}

// STRATA_HIP_RAW_BUFFER_WEIGHTS (rdna_rawbuf_mode(): 0 off, 1 buffer loads, 2 buffer loads + slc): up to 8 columns, the tree's unroll counts only
// (an STRATA_RDNA_UNR override or a wider slice runs the pointer kernels), never Q3_K (type 11 has its own kernels).
std::atomic<int> g_rb_test{-1};
inline int rdna_rawbuf_mode() {
    const int t = g_rb_test.load(std::memory_order_relaxed);
    if (t >= 0) return t <= 2 ? t : 0;
    static const int v = [] {
        const char* e = std::getenv("STRATA_HIP_RAW_BUFFER_WEIGHTS");
        int n = e != nullptr ? std::atoi(e) : 0;
        if (n < 0 || n > 2) n = 0;
        if (n != 0) {
            int dev = 0;
            cudaDeviceProp prop{};
            const bool g11 = cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess && gfx_arch_is_gfx11_wmma(prop.gcnArchName);
            if (!g11) {
                std::fprintf(stderr, "strata: STRATA_HIP_RAW_BUFFER_WEIGHTS=%d ignored: the buffer descriptor word is the gfx11 one\n", n);
                n = 0;
            } else {
                std::fprintf(stderr, "strata: STRATA_HIP_RAW_BUFFER_WEIGHTS=%d: the RDNA dense GEMVs (Q6_K, Q4_K, Q5_K, IQ4_XS, IQ3_S; up to 8 columns) read their weights with buffer loads%s (bitwise the pointer kernels' result)\n",
                             n, n == 2 ? " + slc" : "");
            }
        }
        return n;
    }();
    return v;
}

template <int FMT, int NC>
void kq_launch_nc(unsigned blocks, const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, cudaStream_t s, const uint8_t* w2, float* y2,
                  int n_out2, int unr) {
    if constexpr (FMT != 11) {
        if (unr == 0) {
            const int rb = rdna_rawbuf_mode();
            if (rb == 1) { rdna_kq_kernel<FMT, NC, rdna_unr_default(FMT, NC), 1><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); return; }
            if (rb == 2) { rdna_kq_kernel<FMT, NC, rdna_unr_default(FMT, NC), 2><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); return; }
        }
    }
    switch (unr) {
        case 1: rdna_kq_kernel<FMT, NC, rdna_unr_pick(FMT, NC, 1)><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 2: rdna_kq_kernel<FMT, NC, rdna_unr_pick(FMT, NC, 2)><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 4: rdna_kq_kernel<FMT, NC, rdna_unr_pick(FMT, NC, 4)><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 8: rdna_kq_kernel<FMT, NC, rdna_unr_pick(FMT, NC, 8)><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        default: rdna_kq_kernel<FMT, NC><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
    }
}
template <int NC>
void q6k_launch_nc(unsigned blocks, const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, cudaStream_t s, const uint8_t* w2, float* y2,
                   int n_out2, int unr) {
    if (unr == 0) {   // STRATA_HIP_RAW_BUFFER_WEIGHTS
        const int rb = rdna_rawbuf_mode();
        if (rb == 1) { rdna_q6k_kernel<NC, rdna_unr_default(14, NC), 1><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); return; }
        if (rb == 2) { rdna_q6k_kernel<NC, rdna_unr_default(14, NC), 2><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); return; }
    }
    switch (unr) {
        case 1: rdna_q6k_kernel<NC, rdna_unr_pick(14, NC, 1)><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 2: rdna_q6k_kernel<NC, rdna_unr_pick(14, NC, 2)><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 4: rdna_q6k_kernel<NC, rdna_unr_pick(14, NC, 4)><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 8: rdna_q6k_kernel<NC, rdna_unr_pick(14, NC, 8)><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        default: rdna_q6k_kernel<NC><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
    }
}

template <int FMT>
void kq_launch_slice(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s,
                     const uint8_t* w2, float* y2, int n_out2) {
    const unsigned blocks = (unsigned) ((n_out + 7) / 8 + (w2 ? (n_out2 + 7) / 8 : 0));
    const int unr = ncols <= 8 ? rdna_unr_override() : 0;   // STRATA_RDNA_UNR
    switch (ncols) {
        case 1: kq_launch_nc<FMT, 1>(blocks, wb, x, y, n_in, n_out, s, w2, y2, n_out2, unr); break;
        case 2: kq_launch_nc<FMT, 2>(blocks, wb, x, y, n_in, n_out, s, w2, y2, n_out2, unr); break;
        case 3: kq_launch_nc<FMT, 3>(blocks, wb, x, y, n_in, n_out, s, w2, y2, n_out2, unr); break;
        case 4: kq_launch_nc<FMT, 4>(blocks, wb, x, y, n_in, n_out, s, w2, y2, n_out2, unr); break;
        case 5: kq_launch_nc<FMT, 5>(blocks, wb, x, y, n_in, n_out, s, w2, y2, n_out2, unr); break;
        case 6: kq_launch_nc<FMT, 6>(blocks, wb, x, y, n_in, n_out, s, w2, y2, n_out2, unr); break;
        case 7: kq_launch_nc<FMT, 7>(blocks, wb, x, y, n_in, n_out, s, w2, y2, n_out2, unr); break;
        case 8: kq_launch_nc<FMT, 8>(blocks, wb, x, y, n_in, n_out, s, w2, y2, n_out2, unr); break;
        case 9: rdna_kq_kernel<FMT, 9><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 10: rdna_kq_kernel<FMT, 10><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 11: rdna_kq_kernel<FMT, 11><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 12: rdna_kq_kernel<FMT, 12><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 13: rdna_kq_kernel<FMT, 13><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 14: rdna_kq_kernel<FMT, 14><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 15: rdna_kq_kernel<FMT, 15><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        default: rdna_kq_kernel<FMT, 16><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
    }
}

// wsum32 in the generic warp_sum's order (xor 16, 8, 4, 2, 1): the same ops as wsum32 (row_xmask DPP, permlanex16) taken in the opposite
// order.  x[l] + x[l ^ m] is commutative, so every step is the butterfly step of __shfl_xor_sync and the lane-0 value is the generic tree's.
__device__ __forceinline__ float wsum32_xor_order(float v) {
#define STRATA_DPP6(val, c) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), c, 0xf, 0xf, false))
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
    v += STRATA_DPP6(v, 0x168);
    v += STRATA_DPP6(v, 0x164);
    v += STRATA_DPP6(v, 0x162);
    v += STRATA_DPP6(v, 0x161);
#undef STRATA_DPP6
    return v;
}

__device__ __forceinline__ uint32_t q3k_ld32(const uint8_t* p, bool aligned) {
    return aligned ? *reinterpret_cast<const uint32_t*>(p) : strata::kernels::rq3k_ld32(p);
}

// block sb of a row; in the repacked copy every block is 16-byte aligned (112-byte stride, 256-byte aligned base), which lets the backend merge the
// word loads of a block into 64 / 128-bit loads
template <bool REPACK>
__device__ __forceinline__ const uint8_t* q3k_blk(const uint8_t* wr, int sb, int stride) {
    const uint8_t* b = wr + (size_t) sb * stride;
    if constexpr (REPACK) b = static_cast<const uint8_t*>(__builtin_assume_aligned(b, 16));
    return b;
}

// Q3_K variants of the wave32 GEMV (STRATA_RDNA_Q3K_* switches; the unchanged rdna_kq_kernel<11, NC> still serves STRATA_RDNA_Q3K=1 alone).
//   EXACT : the generic layout's per-slice terms and sums (rdna_q3k_decode.hpp, "STRATA_RDNA_Q3K=exact"): a lane takes 16 values of every block of
//           its parity (two blocks a wave step), four accumulators per column (the generic warps), reduced in the generic order.
//   !EXACT: the fast order of rdna_kq_kernel<11> (a lane takes 8 values of one value group of every block).
//   REPACK: weights are the 112-byte aligned decode copy (aligned 32-bit loads, scales + d one 16-byte record).
//   HOIST : the scales are taken from three 32-bit words once per block and extracted with integer shifts (no per-scale byte loads).
// Every variant is integer-exact in the weight decode and dot products; REPACK and HOIST change no arithmetic (same bits as without).
template <int NC, bool EXACT, bool REPACK, bool HOIST>
__global__ void __launch_bounds__(256) rdna_q3k_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y, int n_in,
                                                       int n_out, const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) {
    constexpr int BB_ = REPACK ? strata::kernels::kRq3kRepackStride : 110;
    const int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (w2 != nullptr && row >= n_out) {
        row -= n_out;
        w = w2;
        y = y2;
        n_out = n_out2;
    }
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const uint8_t* wr = w + (size_t) row * nsb * BB_;
    if constexpr (!EXACT) {
        constexpr int UNR_ = NC <= 2 ? 5 : NC <= 4 ? 3 : NC <= 8 ? 2 : 1;
        const int j = lane >> 2, l0 = (lane & 3) * 8;
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
#pragma unroll UNR_
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* b = q3k_blk<REPACK>(wr, sb, BB_);
            const uint8_t* qp = b + 32 + 32 * (j >> 2) + l0;
            const uint8_t* hp = b + l0;
            const int w0 = (int) strata::kernels::rq3k_w4(q3k_ld32(qp, REPACK), q3k_ld32(hp, REPACK), j);
            const int w1 = (int) strata::kernels::rq3k_w4(q3k_ld32(qp + 4, REPACK), q3k_ld32(hp + 4, REPACK), j);
            float f1;
            if constexpr (HOIST) {
                const uint32_t s0 = q3k_ld32(b + 96, REPACK), s1 = q3k_ld32(b + 100, REPACK), s2 = q3k_ld32(b + 104, REPACK);
                const float d = __half2float(__ushort_as_half((unsigned short) (q3k_ld32(b + 108, REPACK) & 0xffffu)));
                f1 = d * (float) strata::kernels::rq3k_scale_w(s0, s1, s2, 2 * j + (l0 >> 4));
            } else {
                f1 = __half2float(*reinterpret_cast<const __half*>(b + 108)) * (float) strata::kernels::rq3k_scale(b + 96, 2 * j + (l0 >> 4));
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81* xb8 = x + (size_t) c * xs + sb * 8 + j;
                const int* q = reinterpret_cast<const int*>(xb8->qs) + (l0 >> 2);
                const float d8 = __low2float(xb8->ds);
                acc[c] = fmaf(d8 * f1, (float) dot2(w0, w1, q, 0), acc[c]);
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = wsum32(acc[c]);
            if (lane == 0) y[(size_t) c * n_out + row] = v;
        }
    } else {
        const int p = lane >> 4, q = lane & 15, h = q >> 3, q8 = q & 7;
        float t[NC][4];
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int g = 0; g < 4; ++g) t[c][g] = 0.0f;
#pragma unroll 1
        for (int sb0 = p; sb0 < nsb; sb0 += 8) {
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int sb = sb0 + 2 * g;
                if (sb < nsb) {
                    const uint8_t* b = q3k_blk<REPACK>(wr, sb, BB_);
                    const uint32_t vl = q3k_ld32(b + 32 + 4 * q, REPACK), hm = q3k_ld32(b + 4 * q8, REPACK);
                    int sc[4];
                    float d3;
                    if constexpr (HOIST) {
                        const uint32_t s0 = q3k_ld32(b + 96, REPACK), s1 = q3k_ld32(b + 100, REPACK), s2 = q3k_ld32(b + 104, REPACK);
                        d3 = __half2float(__ushort_as_half((unsigned short) (q3k_ld32(b + 108, REPACK) & 0xffffu)));
#pragma unroll
                        for (int i = 0; i < 4; ++i) sc[i] = strata::kernels::rq3k_scale_w(s0, s1, s2, strata::kernels::rq3k_exact_isc(q, i));
                    } else {
                        d3 = __half2float(*reinterpret_cast<const __half*>(b + 108));
#pragma unroll
                        for (int i = 0; i < 4; ++i) sc[i] = strata::kernels::rq3k_scale(b + 96, strata::kernels::rq3k_exact_isc(q, i));
                    }
                    int wq[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) wq[i] = (int) strata::kernels::rq3k_w4(vl, hm, 4 * h + i);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        int dots[4];
                        float d8[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const Q81* xb8 = x + (size_t) c * xs + sb * 8 + 4 * h + i;
                            dots[i] = dot4_s8(wq[i], reinterpret_cast<const int*>(xb8->qs)[q8], 0);
                            d8[i] = __low2float(xb8->ds);
                        }
                        t[c][g] += strata::kernels::rq3k_exact_combine(dots, sc, d8, d3);
                    }
                }
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float v = t[c][0];
            v += t[c][1];
            v += t[c][2];
            v += t[c][3];
            v = wsum32_xor_order(v);
            if (lane == 0) y[(size_t) c * n_out + row] = v;
        }
    }
}

template <bool EXACT, bool REPACK, bool HOIST>
void q3k_launch_slice(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s, const uint8_t* w2, float* y2,
                      int n_out2) {
    const unsigned blocks = (unsigned) ((n_out + 7) / 8 + (w2 ? (n_out2 + 7) / 8 : 0));
#define STRATA_Q3K_CASE(N) \
    case N: rdna_q3k_kernel<N, EXACT, REPACK, HOIST><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
    switch (ncols) {
        STRATA_Q3K_CASE(1) STRATA_Q3K_CASE(2) STRATA_Q3K_CASE(3) STRATA_Q3K_CASE(4)
        STRATA_Q3K_CASE(5) STRATA_Q3K_CASE(6) STRATA_Q3K_CASE(7) STRATA_Q3K_CASE(8)
        default: break;
    }
#undef STRATA_Q3K_CASE
}

// the variant a configuration selects (false: the unchanged rdna_kq_kernel<11, NC> serves it)
void q3k_dispatch(int exact, int repack, int hoist, const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int nc, cudaStream_t s,
                  const uint8_t* w2, float* y2, int n_out2) {
#define STRATA_Q3K_V(E, R, H) \
    if (exact == E && repack == R && hoist == H) { q3k_launch_slice<E == 1, R == 1, H == 1>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2); return; }
    STRATA_Q3K_V(0, 0, 1) STRATA_Q3K_V(0, 1, 0) STRATA_Q3K_V(0, 1, 1)
    STRATA_Q3K_V(1, 0, 0) STRATA_Q3K_V(1, 0, 1) STRATA_Q3K_V(1, 1, 0) STRATA_Q3K_V(1, 1, 1)
#undef STRATA_Q3K_V
    kq_launch_slice<11>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2);
}

// ---- T=8..16 Wave32 INT8 WMMA target-verify GEMM for Q8_0 x Q8_1 (direct __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32) ----
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define STRATA_RDNA_WMMA_I8 1
#else
#define STRATA_RDNA_WMMA_I8 0
#endif

using v4i = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using v8i = __attribute__((__vector_size__(8 * sizeof(int)))) int;

// 1 block = 4 waves (128 threads), 64 output rows (16 per wave) x up to 16 token columns.
// Each K step processes one 32-element Q8_0/Q8_1 block via two 16x16x16 INT8 WMMA ops, scaling per-block in FP32.
__global__ void __launch_bounds__(128) rdna_q80_wmma_t8_kernel(const Q80* __restrict__ w, const Q81* __restrict__ x,
                                                               float* __restrict__ y, int n_in, int n_out, int ncols) {
#if STRATA_RDNA_WMMA_I8
    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int row0 = (blockIdx.x * 4 + wv) * 16;
    const int nb = n_in / 32;

    __shared__ int s_x[16][8];      // [col 0..15][8 int32 = 32 int8]
    __shared__ float s_xd[16];      // [col 0..15] q8_1 scale

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int blk = 0; blk < nb; ++blk) {
        // Cooperatively stage ncols x 32 int8 activations + scales into LDS (128 threads = 16 cols x 8 int32)
        const int sc = tid >> 3;
        const int si = tid & 7;
        if (sc < ncols) {
            const Q81* xb = x + (size_t) sc * nb + blk;
            s_x[sc][si] = reinterpret_cast<const int*>(xb->qs)[si];
            if (si == 0) s_xd[sc] = __low2float(xb->ds);
        } else {
            s_x[sc][si] = 0;
            if (si == 0) s_xd[sc] = 0.0f;
        }
        __syncthreads();

        // Load 16 rows x 32 int8 weights for this wave: lane (half, r16) loads row (row0 + r16)
        const int row = row0 + r16;
        v4i a0 = {0, 0, 0, 0}, a1 = {0, 0, 0, 0};
        float wd = 0.0f;
        if (row < n_out) {
            const Q80* wb = w + (size_t) row * nb + blk;
            wd = __half2float(wb->d);
            const auto* q16 = reinterpret_cast<const uint16_t*>(wb->qs);
            auto ld32 = [&](int idx) -> int {
                return (int) q16[2 * idx] | ((int) q16[2 * idx + 1] << 16);
            };
            a0[0] = ld32(0); a0[1] = ld32(1); a0[2] = ld32(2); a0[3] = ld32(3);
            a1[0] = ld32(4); a1[1] = ld32(5); a1[2] = ld32(6); a1[3] = ld32(7);
        }
        v4i b0 = {s_x[r16][0], s_x[r16][1], s_x[r16][2], s_x[r16][3]};
        v4i b1 = {s_x[r16][4], s_x[r16][5], s_x[r16][6], s_x[r16][7]};
        v8i ci = {0, 0, 0, 0, 0, 0, 0, 0};
        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, ci, false);
        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, ci, false);
        // Output layout on Wave32 WMMA: lane (half, col=r16) holds rows (2*k + half) for k=0..7 at column r16!
        // Fetch wd for row (row0 + 2*k + half) via lane shuffle from lane (2*k + half)
        const float xd = s_xd[r16];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float wdk = __shfl_sync(0xffffffffu, wd, 2 * k + half);
            acc[k] = fmaf(wdk * xd, (float) ci[k], acc[k]);
        }
        __syncthreads();
    }

    if (r16 < ncols) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int out_row = row0 + 2 * k + half;
            if (out_row < n_out) y[(size_t) r16 * n_out + out_row] = acc[k];
        }
    }
#else
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) ncols;
#endif
}

typedef uint32_t u32_a2_t __attribute__((aligned(2), may_alias));

__device__ __forceinline__ uint32_t ld32_a2(const void* p) {
    return *reinterpret_cast<const u32_a2_t*>(p);
}

// Strix Halo (gfx1151, STRATA_HALO_Q4=1 fast mode): Wave32 DPP Q8_0 x Q8_1 decode GEMV (8 rows/CTA, 0 LDS, 0 extra VRAM).
// Replaces 248,320 separate 4-warp LDS CTAs on UD-Q8_K_XL lm_head with 31,040 single-wave-per-row CTAs.
template <int NC>
__global__ void __launch_bounds__(256) rdna_q80_dpp_kernel(const Q80* __restrict__ w, const Q81* __restrict__ x,
                                                           float* __restrict__ y, int n_in, int n_out) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const int nb = n_in / 32;
    const int b_lane = lane >> 2;      // 0..7 blocks processed in parallel per wave step
    const int q_off = (lane & 3) * 8;  // 8 int8s (2 int32 words) per lane within a 32-element block
    const Q80* wr = w + (size_t) row * nb;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int blk = b0 + b_lane;
        if (blk < nb) {
            const Q80* wb = wr + blk;
            const float wd = __half2float(wb->d);
            const int w0 = (int) ld32_a2(wb->qs + q_off);
            const int w1 = (int) ld32_a2(wb->qs + q_off + 4);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81* xb = x + (size_t) c * nb + blk;
                const int* qp = reinterpret_cast<const int*>(xb->qs + q_off);
                int s = dot4_s8(w0, qp[0], 0);
                s = dot4_s8(w1, qp[1], s);
                acc[c] = fmaf(wd * __low2float(xb->ds), (float) s, acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

bool arch_is_rdna3_or_4() {
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (ok[dev] == 0) {
        cudaDeviceProp p{};
        ok[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                   (gfx_arch_is_gfx11_wmma(p.gcnArchName) || gfx_arch_is_gfx12(p.gcnArchName))) ? 2 : 1;
    }
    return ok[dev] == 2;
}

bool arch_is_gfx11_wmma() {
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (ok[dev] == 0) {
        cudaDeviceProp p{};
        ok[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess && gfx_arch_is_gfx11_wmma(p.gcnArchName)) ? 2 : 1;
    }
    return ok[dev] == 2;
}

}  // namespace

void rdna_unr_test_override(int ovr) { g_unr_test.store(ovr, std::memory_order_relaxed); }
void rdna_rawbuf_test_override(int mode) { g_rb_test.store(mode, std::memory_order_relaxed); }   // tests: -1 = the environment, 0 / 1 / 2 = the mode

bool rdna_q6k_enabled() {
    static const int env = [] {
        if (const char* v = std::getenv("STRATA_RDNA_Q6K"); v != nullptr && v[0] != '\0') return v[0] == '1' ? 1 : 0;
        if (const char* f = std::getenv("STRATA_HIP_FAST_DEC"); f != nullptr && f[0] != '\0') return f[0] == '1' ? 2 : 0;
        return -1;
    }();
    if (env == 0) return false;
    if (env == 1) return true;
    if (env == 2) return arch_is_rdna3_or_4();
    return strata::core::rdna23_active() && !strata::core::rdna23_exact();
}

// STRATA_RDNA_Q3K (default off; the Q2_0 pack's Q3_K dense GEMVs on gfx11): the wave32 K-quant kernel for type 11 instead of the generic four-warp
// layout; the engine's RDNA fast-decode gate (rdna_q6k_enabled) applies too.
//   1      the fast order (another summation order than the generic kernel: last bits, the text may differ)
//   exact  the generic kernel's term and sum order reproduced (target: bitwise native_q3_k_mmvq_kernel; checked by rdna_q3k_exact_parity on a GPU,
//          NOT yet run; end-to-end text identity is not established either: STRATA_RDNA_MMVQ_WAVE=3, bitwise in its own parity test, gave
//          different text on the Q2_0 pack)
// + STRATA_RDNA_Q3K_REPACK=1 (aligned 112-byte decode copy, +1.8% VRAM of each repacked matrix on top of the GGUF copy), STRATA_RDNA_Q3K_HOIST=1
// (scales from three words), STRATA_RDNA_Q3K_FUSE=1 (gate + up of the shared expert in one launch).  REPACK / HOIST / FUSE never change a result.
struct Q3kCfg { int mode = 0, repack = 0, hoist = 0, fuse = 0; };
static Q3kCfg& q3k_cfg() {
    static Q3kCfg c = [] {
        Q3kCfg r;
        const char* e = std::getenv("STRATA_RDNA_Q3K");
        if (e != nullptr && std::strcmp(e, "1") == 0) r.mode = 1;
        else if (e != nullptr && std::strcmp(e, "exact") == 0) r.mode = 2;
        auto flag = [](const char* v) { return v != nullptr && std::strcmp(v, "1") == 0 ? 1 : 0; };
        r.repack = flag(std::getenv("STRATA_RDNA_Q3K_REPACK"));
        r.hoist = flag(std::getenv("STRATA_RDNA_Q3K_HOIST"));
        r.fuse = flag(std::getenv("STRATA_RDNA_Q3K_FUSE"));
        return r;
    }();
    return c;
}
static std::unordered_map<const void*, const void*>& q3k_registry() {
    static std::unordered_map<const void*, const void*> r;
    return r;
}
static void q3k_announce() {
    static bool done = false;
    if (done) return;
    done = true;
    const Q3kCfg& c = q3k_cfg();
    if (c.mode == 0) return;
    std::fprintf(stderr, "strata: STRATA_RDNA_Q3K=%s repack=%d hoist=%d fuse=%d: Q3_K wave32 decode GEMV, exactness class %s\n", c.mode == 2 ? "exact" : "1",
                 c.repack, c.hoist, c.fuse,
                 c.mode == 2 ? "E0-target (generic summation order reproduced; GPU parity and end-to-end text NOT verified)"
                             : "E1 (same math as the generic kernel, other summation order; text may differ)");
}

bool rdna_q3k_enabled() { return q3k_cfg().mode != 0; }
bool rdna_q3k_fuse_enabled() { return q3k_cfg().mode != 0 && q3k_cfg().fuse != 0; }
// test hook (rdna_q3k_exact_parity): -1 keeps a field
void rdna_q3k_set_config(int mode, int repack, int hoist, int fuse) {
    Q3kCfg& c = q3k_cfg();
    if (mode >= 0) c.mode = mode;
    if (repack >= 0) c.repack = repack;
    if (hoist >= 0) c.hoist = hoist;
    if (fuse >= 0) c.fuse = fuse;
}
bool rdna_q3k_repack_requested() { return q3k_cfg().mode != 0 && q3k_cfg().repack != 0; }
bool rdna_q3k_repack_enabled() { return rdna_q3k_repack_requested() && rdna_q6k_enabled(); }
bool rdna_q3k_repack_eligible(int n_in, int n_out) { return n_in > 0 && n_out > 0 && n_in % QK == 0; }
size_t rdna_q3k_packed_bytes(int n_in, int n_out) { return (size_t) (n_in / QK) * (size_t) n_out * strata::kernels::kRq3kRepackStride; }
void rdna_q3k_pack_host(const void* src, void* dst, int n_in, int n_out) {
    const size_t nb = (size_t) (n_in / QK) * (size_t) n_out;
    for (size_t b = 0; b < nb; ++b)
        strata::kernels::rq3k_repack_block(static_cast<const uint8_t*>(src) + b * strata::kernels::kRq3kBlock,
                                           static_cast<uint8_t*>(dst) + b * strata::kernels::kRq3kRepackStride);
}
void rdna_q3k_register(const void* gguf_weights, const void* packed) { q3k_registry()[gguf_weights] = packed; }
void rdna_q3k_unregister(const void* gguf_weights) { q3k_registry().erase(gguf_weights); }

bool rdna_kq_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    return rdna_kq_mmvq2(type, w, xq, y, n_in, n_out, ncols, stream, nullptr, nullptr, 0);
}

bool rdna_kq_mmvq2(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                   const void* w2v, float* y2, int n_out2) {
    if (!rdna_q6k_enabled() || n_in % QK != 0 || ncols < 1 || ncols > 16) return false;
    if (w2v != nullptr && n_out % 8 != 0) return false;
    if (type == 11 && !rdna_q3k_enabled()) return false;
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* w2 = static_cast<const uint8_t*>(w2v);
    int q3_exact = 0, q3_repack = 0, q3_hoist = 0;
    if (type == 11) {
        const Q3kCfg& qc = q3k_cfg();
        q3_exact = qc.mode == 2 ? 1 : 0;
        q3_hoist = qc.hoist;
        if (qc.repack != 0 && !q3k_registry().empty()) {   // STRATA_RDNA_Q3K_REPACK: the decode copies, both matrices or neither
            const auto f1 = q3k_registry().find(w);
            const auto f2 = w2 != nullptr ? q3k_registry().find(w2) : q3k_registry().end();
            const bool r1 = f1 != q3k_registry().end(), r2 = w2 != nullptr && f2 != q3k_registry().end();
            if (w2 != nullptr && r1 != r2) return false;   // a mixed pair: the caller launches the two separately
            if (r1) {
                wb = static_cast<const uint8_t*>(f1->second);
                if (w2 != nullptr) w2 = static_cast<const uint8_t*>(f2->second);
                q3_repack = 1;
            }
        }
        q3k_announce();
        strata::dispatch::served(w2 != nullptr ? "rdna.mmvq.kq_q3k_pair" : q3_exact ? "rdna.mmvq.kq_q3k_exact" : "rdna.mmvq.kq_q3k");
    } else {
        strata::dispatch::served(type == 12 ? "rdna.mmvq.kq_q4k" : type == 13 ? "rdna.mmvq.kq_q5k" : type == 23 ? "rdna.mmvq.kq_iq4xs" : "rdna.mmvq.kq_iq3s");
    }
    const auto* x = static_cast<const Q81*>(xq);
    cudaStream_t s = (cudaStream_t) stream;
    const int xs = n_in / 32;
    // Q8_0 / Q8_1-kind types (8, 18) go through hip_unsloth_dp4a_mmvq, which takes 8 columns a call: STRATA_RDNA_KQ_MAXCOLS does not touch them
    const int step = (type == 8 || type == 18) ? 8 : (type == 11 && (q3_exact || q3_repack || q3_hoist) ? (rdna_kq_maxcols() < 8 ? rdna_kq_maxcols() : 8) : rdna_kq_maxcols());
    for (int c0 = 0; c0 < ncols; c0 += step) {
        const int nc = (ncols - c0) < step ? (ncols - c0) : step;
        const Q81* xc = x + (size_t) c0 * xs;
        float* yc = y + (size_t) c0 * n_out;
        float* y2c = y2 ? (y2 + (size_t) c0 * n_out2) : nullptr;
        switch (type) {
            case 12:
                if (ncols < 4 && std::getenv("STRATA_RDNA_KQ_ALL") == nullptr &&
                    !(strata::core::rdna23_active() && !strata::core::rdna23_exact()) && !strata::core::halo_q4_fast()) return false;   // RDNA23 (not exact) or the Strix Halo fast form
                kq_launch_slice<12>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 13:
                if (ncols < 4 && std::getenv("STRATA_RDNA_KQ_ALL") == nullptr &&
                    !(strata::core::rdna23_active() && !strata::core::rdna23_exact()) && !strata::core::halo_q4_fast()) return false;
                kq_launch_slice<13>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 23:
                kq_launch_slice<23>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 21:
                kq_launch_slice<21>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 11:
                q3k_dispatch(q3_exact, q3_repack, q3_hoist, wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 8:
            case 18:
                if (w2 != nullptr) return false;
                if (!strata::kernels::hip_unsloth::hip_unsloth_dp4a_mmvq(type, wb, xc, yc, n_in, n_out, nc, 1.0f, s)) {
                    return false;
                }
                break;
            default:
                return false;
        }
    }
    return true;
}

bool rdna_q6k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    return rdna_q6k_mmvq2(w, xq, y, n_in, n_out, ncols, stream, nullptr, nullptr, 0);
}

bool rdna_q6k_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                    const void* w2v, float* y2, int n_out2) {
    if (!rdna_q6k_enabled() || n_in % QK != 0 || ncols < 1 || ncols > 16) return false;
    if (w2v != nullptr && n_out % 8 != 0) return false;
    strata::dispatch::served("rdna.q6k.wave");
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* w2 = static_cast<const uint8_t*>(w2v);
    const auto* x = static_cast<const Q81*>(xq);
    const unsigned blocks = (unsigned) ((n_out + 7) / 8 + (w2 ? (n_out2 + 7) / 8 : 0));
    cudaStream_t s = (cudaStream_t) stream;
    const int xs = n_in / 32;
    const int step = rdna_kq_maxcols();   // STRATA_RDNA_KQ_MAXCOLS, default 8
    for (int c0 = 0; c0 < ncols; c0 += step) {
        const int nc = (ncols - c0) < step ? (ncols - c0) : step;
        const Q81* xc = x + (size_t) c0 * xs;
        float* yc = y + (size_t) c0 * n_out;
        float* y2c = y2 ? (y2 + (size_t) c0 * n_out2) : nullptr;
        const int unr = nc <= 8 ? rdna_unr_override() : 0;   // STRATA_RDNA_UNR
        switch (nc) {
            case 1: q6k_launch_nc<1>(blocks, wb, xc, yc, n_in, n_out, s, w2, y2c, n_out2, unr); break;
            case 2: q6k_launch_nc<2>(blocks, wb, xc, yc, n_in, n_out, s, w2, y2c, n_out2, unr); break;
            case 3: q6k_launch_nc<3>(blocks, wb, xc, yc, n_in, n_out, s, w2, y2c, n_out2, unr); break;
            case 4: q6k_launch_nc<4>(blocks, wb, xc, yc, n_in, n_out, s, w2, y2c, n_out2, unr); break;
            case 5: q6k_launch_nc<5>(blocks, wb, xc, yc, n_in, n_out, s, w2, y2c, n_out2, unr); break;
            case 6: q6k_launch_nc<6>(blocks, wb, xc, yc, n_in, n_out, s, w2, y2c, n_out2, unr); break;
            case 7: q6k_launch_nc<7>(blocks, wb, xc, yc, n_in, n_out, s, w2, y2c, n_out2, unr); break;
            case 8: q6k_launch_nc<8>(blocks, wb, xc, yc, n_in, n_out, s, w2, y2c, n_out2, unr); break;
            case 9: rdna_q6k_kernel<9><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 10: rdna_q6k_kernel<10><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 11: rdna_q6k_kernel<11><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 12: rdna_q6k_kernel<12><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 13: rdna_q6k_kernel<13><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 14: rdna_q6k_kernel<14><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 15: rdna_q6k_kernel<15><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            default: rdna_q6k_kernel<16><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
        }
    }
    return true;
}

bool rdna_q80_wmma_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!rdna_q6k_enabled()) return false;
    static const bool wmma_dec_off = [] {
        const char* v = std::getenv("STRATA_RDNA_Q80_WMMA");
        return v != nullptr && v[0] == '0';
    }();
    if (wmma_dec_off) return false;
    if (ncols < 8 || ncols > 16 || (n_in % 32) != 0 || n_out < 64) return false;
    if (!arch_is_gfx11_wmma()) {
        return strata::kernels::hip_unsloth::hip_unsloth_wmma_q80_mmvq(w, xq, y, n_in, n_out, ncols, stream);
    }
    const unsigned blocks = (unsigned) ((n_out + 63) / 64);
    rdna_q80_wmma_t8_kernel<<<blocks, 128, 0, (cudaStream_t) stream>>>(
        static_cast<const Q80*>(w), static_cast<const Q81*>(xq), y, n_in, n_out, ncols);
    return true;
}

bool rdna_q80_dpp_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!rdna_q6k_enabled() || ncols < 1 || ncols > 7 || (n_in % 32) != 0 || n_out <= 0) return false;
    const auto* wb = static_cast<const Q80*>(w);
    const auto* x = static_cast<const Q81*>(xq);
    const unsigned blocks = (unsigned) ((n_out + 7) / 8);
    cudaStream_t s = (cudaStream_t) stream;
    switch (ncols) {
        case 1: rdna_q80_dpp_kernel<1><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 2: rdna_q80_dpp_kernel<2><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 3: rdna_q80_dpp_kernel<3><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 4: rdna_q80_dpp_kernel<4><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 5: rdna_q80_dpp_kernel<5><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 6: rdna_q80_dpp_kernel<6><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        default: rdna_q80_dpp_kernel<7><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
    }
    return true;
}

#else

void rdna_unr_test_override(int) {}
void rdna_rawbuf_test_override(int) {}
bool rdna_q6k_enabled() { return false; }
bool rdna_q3k_enabled() { return false; }
bool rdna_q3k_fuse_enabled() { return false; }
void rdna_q3k_set_config(int, int, int, int) {}
bool rdna_q3k_repack_requested() { return false; }
bool rdna_q3k_repack_enabled() { return false; }
bool rdna_q3k_repack_eligible(int, int) { return false; }
size_t rdna_q3k_packed_bytes(int, int) { return 0; }
void rdna_q3k_pack_host(const void*, void*, int, int) {}
void rdna_q3k_register(const void*, const void*) {}
void rdna_q3k_unregister(const void*) {}
bool rdna_q6k_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q6k_mmvq2(const void*, const void*, float*, int, int, int, void*, const void*, float*, int) { return false; }
bool rdna_kq_mmvq(int, const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_kq_mmvq2(int, const void*, const void*, float*, int, int, int, void*, const void*, float*, int) { return false; }
bool rdna_q80_wmma_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q80_dpp_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }

#endif

}  // namespace strata::kernels
