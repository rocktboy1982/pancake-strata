// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/kernels/cuda/head_bound_prune.cu - STRATA_HEAD_BOUND_PRUNE, the HIP (RDNA3 / gfx11, wave32) port of the exact two-stage residual-norm LM head that
// upstream has for sm_80+ as vhead_bitplane.cu.  The idea and the bound are upstream's; this file is its own code, shaped like rdna_mmvq.cu's Q6_K GEMV
// (one wave per row, sudot4, the same DPP reduction) so that stage 2 is bitwise the unpruned head's.  Rule, proof and the host-checked pieces:
// head_bound_prune_rule.hpp.  CUDA, gfx906 and Metal builds get the stubs at the end of the file (the switch refuses there).
//
// Per window (columns in slices of 8; every launch is stream-ordered, no sync, no allocation: the window's graph captures it):
//   prep     one block a column: ||x|| per 256-weight group (xn, from the q8_1 codes and scales, exact integer sums of squares), ||x||, reset of the
//            column's lo / seed / best / counters
//   stage1   one wave a row: a_v = plane . x (sudot4 on the 4-bit levels, 8 weights a lane per group), the slack s_v, up_v = a + s + m, lowb_v = a - s - m;
//            writes up_v, raises lo[c] with lowb (an atomic only when it improves the running value) and tracks the best approximate row (the seed)
//   seed     one wave a column: the EXACT logit of the seed row (stage 2's arithmetic) raises lo[c] again (the winner's own -s penalty is gone), and
//            lo before the seed is kept for the log line
//   compact  rows with !(up < lo) go to a per-column list (a ballot a wave, one atomicAdd)
//   exact    a grid-stride over each column's survivors, one wave a row, the exact logit; the best (value, lowest row) is an atomicMax of a 64-bit key
//   extract  token ids, non-finite flags, the window's winning logits, the totals for the log line
#include "strata/kernels/head_bound_prune.hpp"
#include "strata/kernels/head_bound_prune_rule.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace strata::kernels {
// the switch, read once (in every build: the builds that cannot run it say so at startup)
bool head_prune_requested() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HEAD_BOUND_PRUNE");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}
}  // namespace strata::kernels

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strata::kernels {

bool rdna_q6k_enabled();   // rdna_mmvq.cu

namespace hbp_dev {

namespace hbp = ::strata::kernels::hbp;

constexpr int kSlice = 8;        // columns a pass (the unpruned head's slices are 8 too)
constexpr int kMaxT = 16;
constexpr int kExactBlocks = 64; // stage 2: 64 blocks x 8 waves a column
constexpr int kLogEvery = 128;

struct Q81 {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36);

// the DPP reduction of rdna_mmvq.cu's wsum32, verbatim: lane 0 holds the sum
__device__ __forceinline__ float wsum32(float v) {
#define STRATA_HBP_DPP(val, c) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), c, 0xf, 0xf, false))
    v += STRATA_HBP_DPP(v, 0x161);
    v += STRATA_HBP_DPP(v, 0x162);
    v += STRATA_HBP_DPP(v, 0x164);
    v += STRATA_HBP_DPP(v, 0x168);
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
#undef STRATA_HBP_DPP
    return v;
}

__device__ __forceinline__ uint32_t ld32u(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }

__device__ __forceinline__ int dot4_s8(int w, int a, int acc) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, w, true, a, acc, false);
#else
    return __builtin_amdgcn_sdot4(w, a, acc, false);
#endif
}

// 4 nibbles (a uint16) -> 4 sign-extended int8 bytes
__device__ __forceinline__ int unpack_s4x4(uint32_t p) {
    const uint32_t v = (p & 0x000fu) | ((p & 0x00f0u) << 4) | ((p & 0x0f00u) << 8) | ((p & 0xf000u) << 12);
    return (int) (v | ((v & 0x08080808u) * 0x1eu));
}

// ONE row's exact logit, column x (n_in / 32 blocks of q8_1): rdna_q6k_kernel<1>'s arithmetic, expression for expression (the pointer path, RB = 0).
// Every lane of the wave calls it; lane 0 holds the result.
__device__ __forceinline__ float exact_row_dot(const uint8_t* __restrict__ wr, const Q81* __restrict__ x, int nsb, int lane) {
    const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
    const int ql_off = n * 64 + (qd & 1) * 32 + l;
    const int qh_off = 128 + n * 32 + l;
    const int sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
    const int xb = n * 4 + qd, xi = l >> 2;
    const int hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;
    float acc = 0.0f;
#pragma unroll 5
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * 210;
        const uint32_t l0 = ld32u(b + ql_off), l1 = ld32u(b + ql_off + 4);
        const uint32_t h0 = ld32u(b + qh_off), h1 = ld32u(b + qh_off + 4);
        const int sc = (int) (int8_t) b[sc_off];
        const float d = __half2float(*reinterpret_cast<const __half*>(b + 208));
        const uint32_t lo0 = (l0 >> ns) & 0x0f0f0f0fu, lo1 = (l1 >> ns) & 0x0f0f0f0fu;
        const uint32_t hi0 = ((h0 >> hs) & 0x03030303u) << 4, hi1 = ((h1 >> hs) & 0x03030303u) << 4;
        const int w0 = (int) ((((lo0 | hi0) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const int w1 = (int) ((((lo1 | hi1) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const float ds = d * (float) sc;
        const Q81* xb8 = x + sb * 8 + xb;
        const int* q = reinterpret_cast<const int*>(xb8->qs) + xi;
        int s = dot4_s8(w0, q[0], 0);
        s = dot4_s8(w1, q[1], s);
        acc = fmaf(ds * __low2float(xb8->ds), (float) s, acc);
    }
    return wsum32(acc);
}

__device__ __forceinline__ float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }

// ---- load time: the plane.  One thread a row; the plane layout is row-major so a stage-1 wave reads one contiguous 128 bytes a superblock ----
//   hi[row][b * 4 + p]: 8 nibbles (levels + 8 as two's complement nibbles) of weights 8p .. 8p + 7 of 32-block b
//   d32[row][b], rho[row][sb] (fp16, rounded up), wn[row] (fp16, rounded up: ||plane row||)
__global__ void __launch_bounds__(64) hbp_repack_kernel(const uint8_t* __restrict__ w, uint32_t* __restrict__ hi, uint16_t* __restrict__ d32,
                                                       uint16_t* __restrict__ rho, uint16_t* __restrict__ wn, int n_in, int n_out) {
    const int row = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= n_out) return;
    const int nsb = n_in / 256, nb32 = n_in / 32;
    const uint8_t* wr = w + (size_t) row * nsb * 210;
    double row_plane_sq = 0.0;
    for (int sb = 0; sb < nsb; ++sb) {
        double resid_sq = 0.0;
        for (int g = 0; g < 8; ++g) {
            float wv[32];
            int8_t q[32];
            hbp::q6k_block32(wr + (size_t) sb * 210, g, wv);
            const uint16_t hb = hbp::quantize_block32(wv, q, resid_sq, row_plane_sq);
            const int b = sb * 8 + g;
            d32[(size_t) row * nb32 + b] = hb;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t u = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) u |= ((uint32_t) (int) q[8 * p + k] & 0xfu) << (4 * k);
                hi[(size_t) row * nb32 * 4 + b * 4 + p] = u;
            }
        }
        rho[(size_t) row * nsb + sb] = hbp::float_to_half_up((float) sqrt(resid_sq) * hbp::kNormSafety);
    }
    wn[row] = hbp::float_to_half_up((float) sqrt(row_plane_sq) * hbp::kNormSafety);
}

// ---- per window ----
struct Scratch {
    float* xn;                  // [kSlice][nsb]
    float* xn_tot;              // [kSlice]
    int32_t* lo;                // [kSlice] ordered
    int32_t* lo_pre;            // [kSlice] ordered
    unsigned long long* seed;   // [kSlice] key of the best approximate logit
    unsigned long long* best;   // [kSlice] key of the best exact logit
    uint32_t* cnt;              // [kSlice] survivors
    uint32_t* cnt_pre;          // [kSlice] survivors before the seed
    uint32_t* nf;               // [kSlice]
    float* up;                  // [kSlice][n_out]
    uint32_t* list;             // [kSlice][n_out]
    float* val;                 // [kMaxT] the window's winning logits
    uint32_t* seed_row;         // [kSlice] mode 2: the seed row, evaluated by the packed arithmetic
    uint32_t* seed_cnt;         // [kSlice] 1 if there is a seed
    float* seed_val;            // [kSlice] its logit
    unsigned long long* stats;  // [6]
};

__global__ void __launch_bounds__(256) hbp_prep_kernel(const Q81* __restrict__ x, int nsb, Scratch s) {
    const int c = (int) blockIdx.x;
    const Q81* xc = x + (size_t) c * nsb * 8;
    for (int sb = (int) threadIdx.x; sb < nsb; sb += (int) blockDim.x) {
        float acc = 0.0f;
        for (int b = 0; b < 8; ++b) {
            const Q81* blk = xc + sb * 8 + b;
            int ss = 0;
            const int* q = reinterpret_cast<const int*>(blk->qs);
#pragma unroll
            for (int i = 0; i < 8; ++i) ss = dot4_s8(q[i], q[i], ss);   // exact: sum of squares of 32 int8 <= 520,000
            const float d8 = __low2float(blk->ds);
            acc += (d8 * d8) * (float) ss;
        }
        s.xn[c * nsb + sb] = sqrtf(acc) * hbp::kNormSafety;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int sb = 0; sb < nsb; ++sb) t += s.xn[c * nsb + sb] * s.xn[c * nsb + sb];
        const float xt = sqrtf(t) * hbp::kNormSafety;
        s.xn_tot[c] = xt;
        s.lo[c] = hbp::f2o(hbp::neg_inf());
        s.lo_pre[c] = hbp::f2o(hbp::neg_inf());
        s.seed[c] = 0ull;
        s.best[c] = 0ull;
        s.cnt[c] = 0u;
        s.cnt_pre[c] = 0u;
        s.nf[c] = hbp::finite(xt) ? 0u : 1u;
    }
}

template <int NC>
__global__ void __launch_bounds__(256) hbp_stage1_kernel(const uint32_t* __restrict__ hi, const uint16_t* __restrict__ d32, const uint16_t* __restrict__ rho,
                                                        const uint16_t* __restrict__ wn, const Q81* __restrict__ x, int n_in, int n_out, Scratch s) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const int nsb = n_in / 256, nb32 = n_in / 32;
    const int blk = lane >> 2, part = lane & 3;
    const uint32_t* hr = hi + (size_t) row * nb32 * 4;
    const uint16_t* dr = d32 + (size_t) row * nb32;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
#pragma unroll 2
    for (int sb = 0; sb < nsb; ++sb) {
        const uint32_t u = hr[sb * 32 + lane];   // block sb*8 + blk, weights 8*part .. 8*part + 7
        const float d = h2f(dr[sb * 8 + blk]);
        const int w0 = unpack_s4x4(u & 0xffffu), w1 = unpack_s4x4(u >> 16);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb = x + (size_t) c * nb32 + sb * 8 + blk;
            const int* q = reinterpret_cast<const int*>(xb->qs) + 2 * part;
            int si = dot4_s8(w0, q[0], 0);
            si = dot4_s8(w1, q[1], si);
            acc[c] = fmaf(d * __low2float(xb->ds), (float) si, acc[c]);
        }
    }
    float a[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) a[c] = wsum32(acc[c]);
    if (lane != 0) return;
    const float wnr = h2f(wn[row]);
    const uint16_t* rr = rho + (size_t) row * nsb;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float sl = 0.0f;
        for (int sb = 0; sb < nsb; ++sb) sl += h2f(rr[sb]) * s.xn[c * nsb + sb];
        float lowb, upb;
        hbp::bounds(a[c], wnr * s.xn_tot[c], sl, lowb, upb);
        s.up[(size_t) c * n_out + row] = upb;
        if (hbp::finite(lowb) && hbp::finite(upb)) {
            const int32_t o = hbp::f2o(lowb);
            if (o > *(volatile int32_t*) &s.lo[c]) atomicMax(&s.lo[c], o);
            const unsigned long long k = hbp::pack_key(a[c], (uint32_t) row);
            if (k > *(volatile unsigned long long*) &s.seed[c]) atomicMax(&s.seed[c], k);
        } else {
            s.nf[c] = 1u;   // the row stays a survivor (!(NaN < lo) and inf bounds), the column is flagged
        }
    }
}

__global__ void __launch_bounds__(32) hbp_seed_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x, int n_in, Scratch s) {
    const int c = (int) blockIdx.x, lane = (int) threadIdx.x;
    const int nsb = n_in / 256;
    if (lane == 0) s.lo_pre[c] = s.lo[c];
    const unsigned long long key = s.seed[c];
    if (key == 0ull) return;
    const uint32_t row = hbp::key_row(key);
    const float L = exact_row_dot(w + (size_t) row * nsb * 210, x + (size_t) c * nsb * 8, nsb, lane);
    if (lane == 0) {
        if (hbp::finite(L)) {
            const int32_t o = hbp::f2o(L);
            if (o > *(volatile int32_t*) &s.lo[c]) atomicMax(&s.lo[c], o);
        } else {
            s.nf[c] = 1u;
        }
        if (hbp::can_win(L)) {
            const unsigned long long k = hbp::pack_key(L, row);
            if (k > *(volatile unsigned long long*) &s.best[c]) atomicMax(&s.best[c], k);
        }
    }
}

// mode 2 (the packed / generic head arithmetic, native_q6_k_rows): the seed row goes through that kernel, these three kernels wrap it
__global__ void __launch_bounds__(32) hbp_seed_prep_kernel(int ncols, Scratch s) {
    const int c = (int) threadIdx.x;
    if (c >= ncols) return;
    const unsigned long long key = s.seed[c];
    s.seed_row[c] = key != 0ull ? hbp::key_row(key) : 0u;
    s.seed_cnt[c] = key != 0ull ? 1u : 0u;
    s.lo_pre[c] = s.lo[c];
}

__global__ void __launch_bounds__(32) hbp_seed_fold_kernel(int ncols, Scratch s) {
    const int c = (int) threadIdx.x;
    if (c >= ncols || s.seed_cnt[c] == 0u) return;
    const float L = s.seed_val[c];
    const uint32_t row = s.seed_row[c];
    if (hbp::finite(L)) {
        const int32_t o = hbp::f2o(L);
        if (o > s.lo[c]) s.lo[c] = o;
    } else {
        s.nf[c] = 1u;
    }
    if (hbp::can_win(L)) {
        const unsigned long long k = hbp::pack_key(L, row);
        if (k > s.best[c]) s.best[c] = k;
    }
}

// mode 2: the survivors' logits are in vals (native_q6_k_rows); the best (value, lowest row) key
__global__ void __launch_bounds__(256) hbp_reduce_kernel(int n_out, Scratch s, const float* __restrict__ vals) {
    const int c = (int) blockIdx.y;
    const unsigned count = *(volatile uint32_t*) &s.cnt[c];
    for (unsigned i = blockIdx.x * 256u + threadIdx.x; i < count; i += gridDim.x * 256u) {
        const float L = vals[(size_t) c * n_out + i];
        if (!hbp::finite(L)) s.nf[c] = 1u;
        if (hbp::can_win(L)) {
            const unsigned long long k = hbp::pack_key(L, s.list[(size_t) c * n_out + i]);
            if (k > *(volatile unsigned long long*) &s.best[c]) atomicMax(&s.best[c], k);
        }
    }
}

__global__ void __launch_bounds__(256) hbp_compact_kernel(int n_out, Scratch s) {
    const int c = (int) blockIdx.y;
    const int v = (int) (blockIdx.x * 256 + threadIdx.x);
    const int lane = (int) (threadIdx.x & 31);
    const float lo = hbp::o2f(s.lo[c]), lop = hbp::o2f(s.lo_pre[c]);
    const bool in = v < n_out;
    const float u = in ? s.up[(size_t) c * n_out + v] : hbp::neg_inf();
    const bool sv = in && hbp::survives(u, lo);
    const bool sp = in && hbp::survives(u, lop);
    const unsigned mv = __ballot_sync(0xffffffffu, sv), mp = __ballot_sync(0xffffffffu, sp);
    if (mp != 0u && lane == 0) atomicAdd(&s.cnt_pre[c], (unsigned) __popc(mp));
    if (mv == 0u) return;
    unsigned base = 0u;
    if (lane == 0) base = atomicAdd(&s.cnt[c], (unsigned) __popc(mv));
    base = __shfl_sync(0xffffffffu, base, 0);
    if (sv) s.list[(size_t) c * n_out + base + (unsigned) __popc(mv & ((1u << lane) - 1u))] = (uint32_t) v;
}

__global__ void __launch_bounds__(256) hbp_exact_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x, int n_in, int n_out, Scratch s) {
    const int c = (int) blockIdx.y, lane = (int) (threadIdx.x & 31);
    const int nsb = n_in / 256;
    const unsigned count = *(volatile uint32_t*) &s.cnt[c];
    const unsigned stride = gridDim.x * 8u;
    for (unsigned i = blockIdx.x * 8u + (threadIdx.x >> 5); i < count; i += stride) {
        const uint32_t row = s.list[(size_t) c * n_out + i];
        const float L = exact_row_dot(w + (size_t) row * nsb * 210, x + (size_t) c * nsb * 8, nsb, lane);
        if (lane == 0) {
            if (!hbp::finite(L)) s.nf[c] = 1u;
            if (hbp::can_win(L)) {
                const unsigned long long k = hbp::pack_key(L, row);
                if (k > *(volatile unsigned long long*) &s.best[c]) atomicMax(&s.best[c], k);
            }
        }
    }
}

__global__ void __launch_bounds__(32) hbp_extract_kernel(int ncols, int col0, int n_out, int32_t* __restrict__ out, uint32_t* __restrict__ out_nf, int nf_stride,
                                                        Scratch s) {
    const int c = (int) threadIdx.x;
    if (c == 0) atomicAdd(&s.stats[0], 1ull);
    if (c >= ncols) return;
    const unsigned long long key = s.best[c];
    out[c] = key != 0ull ? (int32_t) hbp::key_row(key) : 0;
    s.val[col0 + c] = key != 0ull ? hbp::key_value(key) : hbp::neg_inf();
    if (out_nf != nullptr) {
        for (int i = 0; i < nf_stride; ++i) out_nf[(size_t) c * nf_stride + i] = (i == 0) ? s.nf[c] : 0u;
    }
    const unsigned long long cn = s.cnt[c];
    atomicAdd(&s.stats[1], 1ull);
    atomicAdd(&s.stats[2], (unsigned long long) s.cnt_pre[c]);
    atomicAdd(&s.stats[3], cn);
    atomicMax(&s.stats[4], cn);
    if (s.nf[c] != 0u) atomicAdd(&s.stats[5], 1ull);
    (void) n_out;
}

}  // namespace hbp_dev

struct HeadPruneHandle {
    int n_in = 0, n_out = 0, nsb = 0, nb32 = 0;
    const uint8_t* raw_w = nullptr;
    uint32_t* hi = nullptr;
    uint16_t* d32 = nullptr;
    uint16_t* rho = nullptr;
    uint16_t* wn = nullptr;
    void* scratch_blob = nullptr;
    hbp_dev::Scratch s{};
    size_t bytes = 0;
    int mode = 1;   // 1: stage 2 is rdna_q6k_kernel's arithmetic, 2: native_q6_k_packed_kernel's (native_q6_k_head_path)
    int ticks = 0;
    unsigned long long last[6] = {0, 0, 0, 0, 0, 0};
    unsigned long long logged = 0;
};

namespace {

struct Sizes {
    size_t hi, d32, rho, wn, xn, xn_tot, small64, small32, up, list, val, stats, total;
};
Sizes sizes_for(int n_in, int n_out) {
    Sizes z{};
    const size_t nb32 = (size_t) n_in / 32, nsb = (size_t) n_in / 256, K = hbp_dev::kSlice;
    z.hi = (size_t) n_out * nb32 * 4 * sizeof(uint32_t);
    z.d32 = (size_t) n_out * nb32 * sizeof(uint16_t);
    z.rho = (size_t) n_out * nsb * sizeof(uint16_t);
    z.wn = (size_t) n_out * sizeof(uint16_t);
    z.xn = K * nsb * sizeof(float);
    z.xn_tot = K * sizeof(float);
    z.small64 = 2 * K * sizeof(unsigned long long);   // seed, best
    z.small32 = 5 * K * sizeof(uint32_t);             // lo, lo_pre, cnt, cnt_pre, nf
    z.up = K * (size_t) n_out * sizeof(float);
    z.list = K * (size_t) n_out * sizeof(uint32_t);
    z.val = hbp_dev::kMaxT * sizeof(float);
    z.stats = 8 * sizeof(unsigned long long);
    z.total = z.hi + z.d32 + z.rho + z.wn + z.xn + z.xn_tot + z.small64 + z.small32 + z.up + z.list + z.val + z.stats;
    return z;
}

template <int NC>
void launch_stage1(HeadPruneHandle* h, const hbp_dev::Q81* x, cudaStream_t st) {
    hbp_dev::hbp_stage1_kernel<NC><<<(unsigned) ((h->n_out + 7) / 8), 256, 0, st>>>(h->hi, h->d32, h->rho, h->wn, x, h->n_in, h->n_out, h->s);
}

}  // namespace

bool head_prune_supported(int ggml_type, const void* weights, int n_in, int n_out, std::string& why) {
    if (ggml_type != 14) {
        why = "the head is not Q6_K (ggml type " + std::to_string(ggml_type) + ")";
        return false;
    }
    int dev = 0;
    cudaDeviceProp pr{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&pr, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        why = "no device";
        return false;
    }
    if (pr.warpSize != 32) {
        why = "not a wave32 device";
        return false;
    }
    if (native_q6_k_head_path(weights, n_in, n_out) == 0) {
        why = "the head's decode kernel is neither the RDNA Q6_K kernel nor the packed / generic exact layout (STRATA_MMVQ multi-column layout off, or a narrow row)";
        return false;
    }
    return true;
}

size_t head_prune_bytes_needed(int n_in, int n_out) { return n_in > 0 && n_out > 0 ? sizes_for(n_in, n_out).total + 1024 : 0; }   // + the pieces' 16-byte alignment

HeadPruneHandle* head_prune_create(int ggml_type, const void* d_weights, int n_in, int n_out, std::string& why) {
    if (!head_prune_supported(ggml_type, d_weights, n_in, n_out, why)) return nullptr;
    if (d_weights == nullptr || n_in <= 0 || n_out <= 0 || (n_in % 256) != 0) {
        why = "unsupported head shape " + std::to_string(n_out) + " x " + std::to_string(n_in);
        return nullptr;
    }
    auto* h = new HeadPruneHandle();
    h->n_in = n_in;
    h->n_out = n_out;
    h->nsb = n_in / 256;
    h->nb32 = n_in / 32;
    h->raw_w = static_cast<const uint8_t*>(d_weights);
    h->mode = native_q6_k_head_path(d_weights, n_in, n_out);
    const Sizes z = sizes_for(n_in, n_out);
    uint8_t* blob = nullptr;
    // one allocation: the plane (hi, d32, rho, wn) then the scratch; 16-byte aligned pieces
    auto up16 = [](size_t v) { return (v + 15) & ~(size_t) 15; };
    const size_t o_hi = 0, o_d32 = up16(o_hi + z.hi), o_rho = up16(o_d32 + z.d32), o_wn = up16(o_rho + z.rho), o_xn = up16(o_wn + z.wn),
                 o_xt = up16(o_xn + z.xn), o_seed = up16(o_xt + z.xn_tot), o_best = up16(o_seed + hbp_dev::kSlice * sizeof(unsigned long long)),
                 o_lo = up16(o_best + hbp_dev::kSlice * sizeof(unsigned long long)), o_lop = up16(o_lo + hbp_dev::kSlice * 4),
                 o_cnt = up16(o_lop + hbp_dev::kSlice * 4), o_cntp = up16(o_cnt + hbp_dev::kSlice * 4), o_nf = up16(o_cntp + hbp_dev::kSlice * 4),
                 o_up = up16(o_nf + hbp_dev::kSlice * 4), o_list = up16(o_up + z.up), o_val = up16(o_list + z.list), o_stats = up16(o_val + z.val), o_srow = up16(o_stats + z.stats), o_scnt = up16(o_srow + hbp_dev::kSlice * 4),
                 o_sval = up16(o_scnt + hbp_dev::kSlice * 4), total = up16(o_sval + hbp_dev::kSlice * 4);
    if (cudaMalloc((void**) &blob, total) != cudaSuccess) {
        (void) cudaGetLastError();
        why = "cudaMalloc of " + std::to_string(total >> 20) + " MiB failed";
        delete h;
        return nullptr;
    }
    h->scratch_blob = blob;
    h->bytes = total;
    h->hi = reinterpret_cast<uint32_t*>(blob + o_hi);
    h->d32 = reinterpret_cast<uint16_t*>(blob + o_d32);
    h->rho = reinterpret_cast<uint16_t*>(blob + o_rho);
    h->wn = reinterpret_cast<uint16_t*>(blob + o_wn);
    h->s.xn = reinterpret_cast<float*>(blob + o_xn);
    h->s.xn_tot = reinterpret_cast<float*>(blob + o_xt);
    h->s.seed = reinterpret_cast<unsigned long long*>(blob + o_seed);
    h->s.best = reinterpret_cast<unsigned long long*>(blob + o_best);
    h->s.lo = reinterpret_cast<int32_t*>(blob + o_lo);
    h->s.lo_pre = reinterpret_cast<int32_t*>(blob + o_lop);
    h->s.cnt = reinterpret_cast<uint32_t*>(blob + o_cnt);
    h->s.cnt_pre = reinterpret_cast<uint32_t*>(blob + o_cntp);
    h->s.nf = reinterpret_cast<uint32_t*>(blob + o_nf);
    h->s.up = reinterpret_cast<float*>(blob + o_up);
    h->s.list = reinterpret_cast<uint32_t*>(blob + o_list);
    h->s.val = reinterpret_cast<float*>(blob + o_val);
    h->s.stats = reinterpret_cast<unsigned long long*>(blob + o_stats);
    h->s.seed_row = reinterpret_cast<uint32_t*>(blob + o_srow);
    h->s.seed_cnt = reinterpret_cast<uint32_t*>(blob + o_scnt);
    h->s.seed_val = reinterpret_cast<float*>(blob + o_sval);
    if (cudaMemset(h->s.stats, 0, z.stats) != cudaSuccess) {
        (void) cudaGetLastError();
        why = "cudaMemset failed";
        head_prune_destroy(h);
        return nullptr;
    }
    hbp_dev::hbp_repack_kernel<<<(unsigned) ((n_out + 63) / 64), 64>>>(h->raw_w, h->hi, h->d32, h->rho, h->wn, n_in, n_out);
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
        why = "the plane build failed";
        head_prune_destroy(h);
        return nullptr;
    }
    return h;
}

size_t head_prune_bytes(const HeadPruneHandle* h) { return h ? h->bytes : 0; }
int head_prune_mode(const HeadPruneHandle* h) { return h ? h->mode : 0; }

static void print_totals(HeadPruneHandle* h, bool final_line) {
    unsigned long long cur[6];
    if (cudaMemcpy(cur, h->s.stats, sizeof cur, cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    const unsigned long long ds = cur[0] - h->last[0], dc = cur[1] - h->last[1];
    if (dc == 0) return;
    const double n = (double) h->n_out;
    const double pre = (double) (cur[2] - h->last[2]) / (double) dc, fin = (double) (cur[3] - h->last[3]) / (double) dc;
    std::fprintf(stderr,
                 "strata: STRATA_HEAD_BOUND_PRUNE %s (stage 2 = %s): %llu passes, %llu columns: survivors a column %.1f before the seed row, %.1f after (max %llu of %d rows): "
                 "pruned %.2f%% of the rows (%.2f%% before the seed row); non-finite columns %llu\n",
                 final_line ? "total" : "window log", h->mode == 1 ? "rdna_q6k_kernel" : "native_q6_k_packed_kernel", (unsigned long long) ds, (unsigned long long) dc, pre, fin, (unsigned long long) cur[4], h->n_out,
                 100.0 * (1.0 - fin / n), 100.0 * (1.0 - pre / n), (unsigned long long) (cur[5] - h->last[5]));
    for (int i = 0; i < 4; ++i) h->last[i] = cur[i];
    h->last[5] = cur[5];
}

void head_prune_destroy(HeadPruneHandle* h) {
    if (h == nullptr) return;
    if (h->scratch_blob != nullptr) {
        print_totals(h, true);
        cudaFree(h->scratch_blob);
    }
    (void) cudaGetLastError();
    delete h;
}

void head_prune_tick(HeadPruneHandle* h) {
    if (h == nullptr) return;
    if (++h->ticks % hbp_dev::kLogEvery == 0) print_totals(h, false);
}

bool head_prune_argmax(HeadPruneHandle* h, const void* x_q8_1, int T, int32_t* out_tokens, void* stream, uint32_t* out_nonfinite, int nonfinite_stride) {
    if (h == nullptr || x_q8_1 == nullptr || out_tokens == nullptr || T < 1 || T > hbp_dev::kMaxT) return false;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const auto* x = static_cast<const hbp_dev::Q81*>(x_q8_1);
    const size_t xs = (size_t) h->nb32;
    for (int c0 = 0; c0 < T; c0 += hbp_dev::kSlice) {
        const int nc = (T - c0) < hbp_dev::kSlice ? (T - c0) : hbp_dev::kSlice;
        const hbp_dev::Q81* xc = x + (size_t) c0 * xs;
        hbp_dev::hbp_prep_kernel<<<(unsigned) nc, 256, 0, st>>>(xc, h->nsb, h->s);
        switch (nc) {
            case 1: launch_stage1<1>(h, xc, st); break;
            case 2: launch_stage1<2>(h, xc, st); break;
            case 3: launch_stage1<3>(h, xc, st); break;
            case 4: launch_stage1<4>(h, xc, st); break;
            case 5: launch_stage1<5>(h, xc, st); break;
            case 6: launch_stage1<6>(h, xc, st); break;
            case 7: launch_stage1<7>(h, xc, st); break;
            default: launch_stage1<8>(h, xc, st); break;
        }
        if (h->mode == 1) {
            hbp_dev::hbp_seed_kernel<<<(unsigned) nc, 32, 0, st>>>(h->raw_w, xc, h->n_in, h->s);
            hbp_dev::hbp_compact_kernel<<<dim3((unsigned) ((h->n_out + 255) / 256), (unsigned) nc), 256, 0, st>>>(h->n_out, h->s);
            hbp_dev::hbp_exact_kernel<<<dim3((unsigned) hbp_dev::kExactBlocks, (unsigned) nc), 256, 0, st>>>(h->raw_w, xc, h->n_in, h->n_out, h->s);
        } else {
            hbp_dev::hbp_seed_prep_kernel<<<1, 32, 0, st>>>(nc, h->s);
            native_q6_k_rows(h->raw_w, xc, h->n_in, nc, h->s.seed_row, 1, h->s.seed_cnt, h->s.seed_val, 1, 1, stream);
            hbp_dev::hbp_seed_fold_kernel<<<1, 32, 0, st>>>(nc, h->s);
            hbp_dev::hbp_compact_kernel<<<dim3((unsigned) ((h->n_out + 255) / 256), (unsigned) nc), 256, 0, st>>>(h->n_out, h->s);
            native_q6_k_rows(h->raw_w, xc, h->n_in, nc, h->s.list, h->n_out, h->s.cnt, h->s.up, h->n_out, hbp_dev::kExactBlocks, stream);   // up is free: compact has read it
            hbp_dev::hbp_reduce_kernel<<<dim3((unsigned) hbp_dev::kExactBlocks, (unsigned) nc), 256, 0, st>>>(h->n_out, h->s, h->s.up);
        }
        hbp_dev::hbp_extract_kernel<<<1, 32, 0, st>>>(nc, c0, h->n_out, out_tokens + c0,
                                                      out_nonfinite != nullptr ? out_nonfinite + (size_t) c0 * (size_t) nonfinite_stride : nullptr,
                                                      out_nonfinite != nullptr ? nonfinite_stride : 0, h->s);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool head_prune_last_values(HeadPruneHandle* h, int T, float* out_values) {
    if (h == nullptr || out_values == nullptr || T < 1 || T > hbp_dev::kMaxT) return false;
    return cudaMemcpy(out_values, h->s.val, (size_t) T * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool head_prune_stats(HeadPruneHandle* h, unsigned long long out[6]) {
    if (h == nullptr || out == nullptr) return false;
    return cudaMemcpy(out, h->s.stats, 6 * sizeof(unsigned long long), cudaMemcpyDeviceToHost) == cudaSuccess;
}

}  // namespace strata::kernels

#else  // CUDA, gfx906 (wave64): the switch is refused; nothing here runs

namespace strata::kernels {
struct HeadPruneHandle {};
bool head_prune_supported(int, const void*, int, int, std::string& why) {
    why = "this build is not HIP for a wave32 (gfx11) device";
    return false;
}
size_t head_prune_bytes_needed(int, int) { return 0; }
HeadPruneHandle* head_prune_create(int, const void*, int, int, std::string& why) {
    why = "this build is not HIP for a wave32 (gfx11) device";
    return nullptr;
}
void head_prune_destroy(HeadPruneHandle*) {}
size_t head_prune_bytes(const HeadPruneHandle*) { return 0; }
int head_prune_mode(const HeadPruneHandle*) { return 0; }
bool head_prune_argmax(HeadPruneHandle*, const void*, int, int32_t*, void*, uint32_t*, int) { return false; }
void head_prune_tick(HeadPruneHandle*) {}
bool head_prune_last_values(HeadPruneHandle*, int, float*) { return false; }
bool head_prune_stats(HeadPruneHandle*, unsigned long long*) { return false; }
}  // namespace strata::kernels

#endif
