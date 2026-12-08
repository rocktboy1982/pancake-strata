// src/kernels/cuda/qsa_decode_attn.cu - see include/strata/kernels/qsa_decode_attn.hpp.
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_split.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/kernels/qsa_decode_attn_wmma.hpp"
#include "strata/core/rdna23_opt.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/pdl.hpp"

#if defined(__HIPCC__) || (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 900))
#define STRATA_PDL_RESTRICT_SM90 __restrict__
#else
#define STRATA_PDL_RESTRICT_SM90
#endif
#if defined(STRATA_HIP_GFX906)
#include "strata/kernels/gfx_arch.hpp"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

constexpr int HD = 256;          // head_dim
constexpr int G = strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv;   // query heads per KV head (12 for Flash-Next; 1..16, a multiple of 4)
static_assert(G % 4 == 0 && G <= 16, "qsa_decode_attn: query heads per KV head must be 4, 8, 12 or 16 (float4 probability rows, the 16-lane score reduce)");
static_assert(HD == strata::core::kCompiledGeometry.head_dim && G == strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv, "qsa_decode_attn is compiled for core/geometry.hpp");
constexpr int CHUNK = 64;        // cells per block
static_assert(CHUNK == kQsaDecodeAttnChunk, "qsa_decode_attn_wmma.cu writes the same partials");
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// 8 consecutive values of one cell's key or value row for KV head `kvh`, dimensions [d0, d0+8).
// Per-format bodies; `load8` below is the KV_MODE dispatcher. value=false is the K side, true the V side.
__device__ __forceinline__ void load8_f16(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const uint16_t* base = (value ? p.v_pool : p.k_pool) + row * HD + d0;
    const uint4 raw = *reinterpret_cast<const uint4*>(base);
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
}
__device__ __forceinline__ void load8_q8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const int8_t* codes = (value ? p.v_q : p.k_q) + row * HD + d0;
    const uint16_t sbits = (value ? p.v_scale : p.k_scale)[row * (HD / KV_Q8_GROUP) + d0 / KV_Q8_GROUP];
    const float sc = __half2float(__ushort_as_half(sbits));
    const uint2 raw = *reinterpret_cast<const uint2*>(codes);
    const int8_t* c = reinterpret_cast<const int8_t*>(&raw);
#if defined(STRATA_KV_FP8)
    if (qsa_pools_fp8(p)) {   // --kv fp8: E4M3 bytes in the int8 layout (kv_fp8.hpp); uniform per launch
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = kv_fp8_to_f32((uint8_t) c[j]) * sc;
        return;
    }
#endif
#pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = (float) c[j] * sc;
}
// One int8-layout code as a float (before the scale): an INT8 code, or an E4M3 byte under --kv fp8 (builds without STRATA_KV_FP8: the plain cast)
#if defined(STRATA_KV_FP8)
#define Q8_CODE(p, c) (qsa_pools_fp8(p) ? kv_fp8_to_f32((uint8_t) (c)) : (float) (c))
#else
#define Q8_CODE(p, c) ((float) (c))
#endif
__device__ __forceinline__ void load8_q4(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
    const int b = d0 / QK4_0;
    const int rem = d0 % QK4_0;
    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>((value ? p.v_q4 : p.k_q4) + row * bytes_per_head) + b;
    const float d = __half2float(__ushort_as_half(blk->d));
    const int j = (rem == 0 || rem == 16) ? 0 : 8;
    const uint8_t* bytes = blk->qs + j;
    if (rem < 16) {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int)(bytes[k] & 0x0F) - 8) * d;
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int)(bytes[k] >> 4) - 8) * d;
    }
}
template <int KV_MODE>
__device__ __forceinline__ void load8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    if constexpr (KV_MODE == 0) load8_f16(p, value, row, d0, out);
    else if constexpr (KV_MODE == 1) load8_q8(p, value, row, d0, out);
    else if constexpr (KV_MODE == 3) {
        // hybrid K8V4: both sides are defined - K unrotated INT8, V rotated Q4_0 - so a value=true call
        // reads the Q4_0 pool instead of dereferencing the null v_q (no call site does today; PR review)
        if (value) load8_q4(p, value, row, d0, out);
        else load8_q8(p, value, row, d0, out);
    } else load8_q4(p, value, row, d0, out);
}

// One cell's G probabilities (G/4 broadcast float4 loads) into the G accumulators: every accumulator takes one fmaf,
// so the sums are the per-head loop's, bit for bit, for any G.
template <int GG> __device__ __forceinline__ void fold_cell(float (&acc)[GG], const float* w, float v) {
    const float4* w4 = reinterpret_cast<const float4*>(w);
    if constexpr (GG == 12) {   // Flash-Next: the expressions this replaced, so its device code is unchanged
        const float4 w0 = w4[0], w1 = w4[1], w2 = w4[2];
        acc[0] = fmaf(w0.x, v, acc[0]);  acc[1] = fmaf(w0.y, v, acc[1]);
        acc[2] = fmaf(w0.z, v, acc[2]);  acc[3] = fmaf(w0.w, v, acc[3]);
        acc[4] = fmaf(w1.x, v, acc[4]);  acc[5] = fmaf(w1.y, v, acc[5]);
        acc[6] = fmaf(w1.z, v, acc[6]);  acc[7] = fmaf(w1.w, v, acc[7]);
        acc[8] = fmaf(w2.x, v, acc[8]);  acc[9] = fmaf(w2.y, v, acc[9]);
        acc[10] = fmaf(w2.z, v, acc[10]); acc[11] = fmaf(w2.w, v, acc[11]);
        return;
    }
#pragma unroll
    for (int i = 0; i < GG / 4; ++i) {
        const float4 x = w4[i];
        acc[4 * i + 0] = fmaf(x.x, v, acc[4 * i + 0]);
        acc[4 * i + 1] = fmaf(x.y, v, acc[4 * i + 1]);
        acc[4 * i + 2] = fmaf(x.z, v, acc[4 * i + 2]);
        acc[4 * i + 3] = fmaf(x.w, v, acc[4 * i + 3]);
    }
}

// the q8_v3 kernel's value loop: Flash-Next (12 heads per KV head) keeps the expressions this kernel always had (its device code is
// unchanged); any other G folds the cell with fold_cell.  A template, so the branch not taken is not instantiated (G is not 12 in a
// non-Flash-Next build, and the 12-element initialiser below would not compile).
template <int GG> __device__ __forceinline__ void fold_cell_v3(float (&acc)[GG], const float* w, float v) {
    if constexpr (GG == 12) {
        const float4 p0 = *reinterpret_cast<const float4*>(&w[0]);
        const float4 p1 = *reinterpret_cast<const float4*>(&w[4]);
        const float4 p2 = *reinterpret_cast<const float4*>(&w[8]);
        const float pr[GG] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w, p2.x, p2.y, p2.z, p2.w};
#pragma unroll
        for (int h = 0; h < GG; ++h) acc[h] = fmaf(pr[h], v, acc[h]);
    } else {
        fold_cell<GG>(acc, w, v);
    }
}


// Exact-intent score reduce-scatter: the same butterfly pairs as twelve warp_sum calls,
// with 16 shuffle exchanges instead of 60. Used only by the opt-in gfx906 INT8
// query-swizzled specialization; softmax, value accumulation and merge are unchanged.
__device__ __forceinline__ float reduce12_gfx906(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + __shfl_xor_sync(0xffffffffu, hi ? part[i] : part[i + 8], 16);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + __shfl_xor_sync(0xffffffffu, hi ? r8[i] : r8[i + 4], 8);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + __shfl_xor_sync(0xffffffffu, hi ? r4[i] : r4[i + 2], 4);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi2 ? r2[0] : r2[1], 2);
    return r1 + __shfl_xor_sync(0xffffffffu, r1, 1);
}
__device__ __forceinline__ int reduce12_head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

// The chunk kernel's body; `p` is the query's KV pools (the call's one set, or blockIdx.z's slot's set).
// (the body is a device function so the batch window's rows kernel below can run it over each query's own pools without
// the default kernel's signature, or the function-pointer types the pre-sm_75 / HIP selections build, changing)
// QMAJOR (STRATA_ATTN_QMAJOR, attn_chunk_qmajor_kernel): the grid is (query, chunk, kv head) instead of (chunk, kv head,
// query) - only which block computes what moves; every block's arithmetic is the default's.
template <int KV_MODE, bool LANE_CELL, bool QUERY_SWIZZLE, bool REDUCE12, bool QMAJOR = false>
__device__ __forceinline__ void attn_chunk_body(const float* STRATA_PDL_RESTRICT_SM90 q, QsaAttnPools p,
                                                const int32_t* STRATA_PDL_RESTRICT_SM90 ids, const int32_t* STRATA_PDL_RESTRICT_SM90 step,
                                                int n_kv_heads, int page_size, float scale,
                                                float* STRATA_PDL_RESTRICT_SM90 part_acc, float* STRATA_PDL_RESTRICT_SM90 part_m,
                                                float* STRATA_PDL_RESTRICT_SM90 part_l, int n_chunks, int cap,
                                                long long scratch_stride, int chunk_ov = -1) {
    pdl_trigger();
    pdl_wait();
    // chunk_ov >= 0 (STRATA_QSA_SPLIT_GRID, attn_chunk_split_kernel): the chunk this call computes, instead of the block's own; -1 (every other
    // caller) is the block's chunk, a compile-time constant there, so those kernels' code is what it was
    // batched form: query blockIdx.z, with its own q row, selection, step and scratch
    const unsigned qz = QMAJOR ? blockIdx.x : blockIdx.z;
    q += (size_t) qz * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) qz * (size_t) cap;
    step += (size_t) qz * kStepCount;
    part_acc += (size_t) qz * (size_t) scratch_stride;
    part_m += (size_t) qz * (size_t) scratch_stride;
    part_l += (size_t) qz * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];     // 12 KB: this KV head's query heads
    __shared__ float sp[G][CHUNK];                // scores, then probabilities
    __shared__ long long srow[CHUNK];             // pool row of each cell (page, kv head, slot)
    const int n_ids = step[kStepWidth];
    const int chunk = chunk_ov >= 0 ? chunk_ov : (QMAJOR ? (int) blockIdx.y : (int) blockIdx.x), kvh = QMAJOR ? (int) blockIdx.z : (int) blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    // Opt-in gfx906 batched attention: a bijective XOR of query dimensions in LDS only. It swaps the two
    // float4 halves of lanes whose bit 2 is set, retaining 16-byte alignment and the 12 KB tile.
    // The scoring reads undo this permutation; FP operands and operation order are unchanged.
    static_assert(!QUERY_SWIZZLE || !LANE_CELL, "query swizzle is for warp scoring only");
    for (int i = t; i < G * HD; i += THREADS) {
        const int d = i % HD;
        const int sd = QUERY_SWIZZLE ? (d ^ ((d >> 3) & 4)) : d;
        sq[i / HD][sd] = q[(size_t) (kvh * G) * HD + i];
    }
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            // a block the KV streaming could not make resident keeps page -1 (ctl[3]); its cells are masked
            // (score -FLT_MAX, weight 0) instead of being read from before the pool.
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    if constexpr (LANE_CELL) {
        // S25 (STRATA_ATTN_LANECELL=1): thread t scores cell t % 64 for heads 3 (t / 64) .. +2 by itself - the same
        // 8-dimension partial per former lane (the identical expression), then the former warp_sum's butterfly as
        // lane 0 ran it (a[l] += a[l + o] for o = 16 .. 1), so every score is bit-identical without 12 shuffle
        // reductions per cell
        constexpr int HPT = G * CHUNK / THREADS;   // heads per thread (3)
        const int c = t % CHUNK, h0 = (t / CHUNK) * HPT;
        if (c >= n_here || srow[c] < 0) {
#pragma unroll
            for (int j = 0; j < HPT; ++j) sp[h0 + j][c] = -FLT_MAX;
        } else {
            float a[HPT][32];
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                float k8[8];
                load8<KV_MODE>(p, false, srow[c], l * 8, k8);
#pragma unroll
                for (int j = 0; j < HPT; ++j) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h0 + j][l * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h0 + j][l * 8 + 4]);
                    float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    a[j][l] = s;
                }
            }
#pragma unroll
            for (int j = 0; j < HPT; ++j) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                    for (int l = 0; l < o; ++l) a[j][l] = a[j][l] + a[j][l + o];
                sp[h0 + j][c] = a[j][0] * scale;
            }
        }
    } else
    // scores: each warp takes cells warp, warp+8, ...; each lane holds 8 of the 256 dimensions.
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) sp[lane][c] = -FLT_MAX;
            continue;
        }
        if constexpr (REDUCE12) {
        float k8[8];
        load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
        float part[16];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const int qflip = QUERY_SWIZZLE ? (lane & 4) : 0;
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
            float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            part[h] = s;
        }
#pragma unroll
        for (int h = G; h < 16; ++h) part[h] = 0.0f;
        const float score = reduce12_gfx906(part, lane);
        const int head = reduce12_head_of_lane(lane);
        if ((lane & 1) == 0 && head < G) sp[head][c] = score * scale;
        } else {
        float k8[8];
        load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const int qflip = QUERY_SWIZZLE ? (lane & 4) : 0;
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
            float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            s = warp_sum(s);
            if (lane == 0) sp[h][c] = s * scale;
        }
        }
    }
    __syncthreads();
    // per-head chunk max and exp-sum: warp w handles heads w and w+8.
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        sp[h][lane] = ea;
        sp[h][lane + 32] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    // values: thread t owns dimension t for all 12 heads.
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    for (int c = 0; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        float v;
        if constexpr (KV_MODE == 0) {
            v = __half2float(__ushort_as_half(p.v_pool[srow[c] * HD + t]));
        } else if constexpr (KV_MODE == 1) {
            const float sc = __half2float(__ushort_as_half(p.v_scale[srow[c] * (HD / KV_Q8_GROUP) + t / KV_Q8_GROUP]));
            v = Q8_CODE(p, p.v_q[srow[c] * HD + t]) * sc;
        } else {   // modes 2 and 3: V is rotated Q4_0 (kv_q4.hpp); the caller rotates the output back
            constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
            const int b = t / QK4_0;
            const int rem = t % QK4_0;
            const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + srow[c] * bytes_per_head) + b;
            const float d = __half2float(__ushort_as_half(blk->d));
            const int j = rem < 16 ? rem : (rem - 16);
            const uint8_t byte = blk->qs[j];
            const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
            v = (float) nibble * d;
        }
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

template <int KV_MODE, bool LANE_CELL = false, bool QUERY_SWIZZLE = false, bool REDUCE12 = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_kernel(const float* q, QsaAttnPools p,
                                                             const int32_t* ids,
                                                             const int32_t* step, int n_kv_heads,
                                                             int page_size, float scale, float* part_acc,
                                                             float* part_m, float* part_l,
                                                             int n_chunks, int cap = 0, long long scratch_stride = 0) {
    attn_chunk_body<KV_MODE, LANE_CELL, QUERY_SWIZZLE, REDUCE12>(q, p, ids, step, n_kv_heads, page_size, scale,
                                                                 part_acc, part_m, part_l, n_chunks, cap,
                                                                 scratch_stride);
}

constexpr int kLegacyAttnSlots = 8;
struct QsaAttnLegacySlots { QsaAttnPools p[kLegacyAttnSlots]; };
static_assert(sizeof(QsaAttnLegacySlots) + 256 <= 4096, "kernel parameter budget");

// Each homogeneous KV mode uses at most five pointers, including its page table.
struct QsaAttnSlotPtrs { const void* k; const void* v; const uint16_t* ks; const uint16_t* vs; const int32_t* pages; };
struct QsaAttnSlotPtrs64 { QsaAttnSlotPtrs p[kQsaAttnMaxSlots]; };
static_assert(sizeof(QsaAttnSlotPtrs) == 5 * sizeof(void*), "unexpected pointer layout");
static_assert(sizeof(QsaAttnSlotPtrs64) + 256 <= 3840, "kernel parameter budget");

template <int MODE>
__device__ __forceinline__ QsaAttnPools unpack_attn_slot(const QsaAttnSlotPtrs& x) {
    QsaAttnPools p{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, x.pages
#if defined(STRATA_KV_FP8)
                   , false
#endif
    };
    if constexpr (MODE == 0) { p.k_pool = (const uint16_t*) x.k; p.v_pool = (const uint16_t*) x.v; }
    else if constexpr (MODE == 1) { p.k_q = (const int8_t*) x.k; p.v_q = (const int8_t*) x.v; p.k_scale = x.ks; p.v_scale = x.vs; }
    else if constexpr (MODE == 2) { p.k_q4 = (const uint8_t*) x.k; p.v_q4 = (const uint8_t*) x.v; }
    else { p.k_q = (const int8_t*) x.k; p.v_q4 = (const uint8_t*) x.v; p.k_scale = x.ks; }
    return p;
}
#if defined(__HIPCC__) || defined(STRATA_EXPERIMENTAL_SM60) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700)
#define STRATA_ATTN_GRID_CONSTANT const
#else
#define STRATA_ATTN_GRID_CONSTANT const __grid_constant__
#endif
// LEADS.md Part O O9 (STRATA_QSA_SPLIT_GRID=N, opt-in, bitwise): attn_chunk_kernel with FEWER blocks than chunks.  The grid is (blocks, n_kv_heads, n_q)
// with blocks = qsa_split_blocks(N, ...) < n_chunks; block b runs chunks b, b + blocks, ... one after the other through the unchanged attn_chunk_body
// (every chunk writes its own partial slot, so the partials, the merge and the output are bit for bit the default's; only the schedule moves).  The
// body reads the chunk's cells into shared memory at its start and its early return (a chunk past the selection) is block-uniform, so the barrier at
// the end of an iteration is reached by every thread and orders the next chunk's shared writes after this chunk's last reads.
template <int KV_MODE, bool LANE_CELL = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_split_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                   const int32_t* __restrict__ ids,
                                                                   const int32_t* __restrict__ step, int n_kv_heads,
                                                                   int page_size, float scale, float* __restrict__ part_acc,
                                                                   float* __restrict__ part_m, float* __restrict__ part_l,
                                                                   int n_chunks, int cap = 0, long long scratch_stride = 0) {
    for (int c = (int) blockIdx.x; c < n_chunks; c += (int) gridDim.x) {
        attn_chunk_body<KV_MODE, LANE_CELL, false, false>(q, p, ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, cap,
                                                          scratch_stride, c);
        __syncthreads();
    }
}

// The same blocks for queries of different slots: query blockIdx.z reads its own slot's pools, everything else is
// attn_chunk_kernel's batched form (qsa_decode_attn_slots).
template <int KV_MODE, bool LANE_CELL>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots_kernel(const float* q, QsaAttnLegacySlots ps,
                                                                   const int32_t* ids,
                                                                   const int32_t* step, int n_kv_heads,
                                                                   int page_size, float scale,
                                                                   float* part_acc,
                                                                   float* part_m,
                                                                   float* part_l, int n_chunks, int cap,
                                                                   long long scratch_stride) {
    attn_chunk_body<KV_MODE, LANE_CELL, false, false>(q, ps.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale,
                                                      part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

// CUDA graph captures the compact descriptor by value, not a borrowed host pointer.
template <int KV_MODE, bool LANE_CELL>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots64_kernel(const float* __restrict__ q, STRATA_ATTN_GRID_CONSTANT QsaAttnSlotPtrs64 ps,
        const int32_t* __restrict__ ids, const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale,
        float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int cap, long long stride) {
    const QsaAttnPools p = unpack_attn_slot<KV_MODE>(ps.p[blockIdx.z]);
    attn_chunk_body<KV_MODE, LANE_CELL, false, false>(q, p, ids, step, n_kv_heads, page_size, scale,
                                                     part_acc, part_m, part_l, n_chunks, cap, stride);
}

// LEADS.md Part L (L7, SILVERTHRONE32/llama.cpp-rdna3-int4, MIT: "every variant of the rotation matvec that went from 112 to 128
// VGPRs lost 1-5%"): STRATA_ATTN_LANECELL_W12=1 (opt-in, bitwise) runs the lane-cell chunk kernels under
// amdgpu_waves_per_eu(12).  Their VGPR counts are 124-126 (tools/pancake/hip_resources.py on this file for gfx1100: occupancy 10 waves
// per SIMD, 4-6 VGPRs above the 12-wave step at 120); the attribute makes the register allocator fit the step.  Only the allocation
// changes, so the output is bit for bit attn_chunk_kernel<KV_MODE, true>'s; if the allocator spills to get there the report of
// hip_resources.py shows SPILL and the switch is not worth running.  HIP only (the attribute is AMDGPU's); on CUDA the two kernels
// are the same code.  KV mode 0 (f16 / f32 pools) is left on the plain kernel: at 12 waves it spills 32 bytes a lane (hip_resources.py).
#if defined(__HIPCC__)
#define STRATA_WAVES12 __attribute__((amdgpu_waves_per_eu(12)))
#else
#define STRATA_WAVES12
#endif
template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) STRATA_WAVES12 attn_chunk_lc12_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc, float* __restrict__ part_m,
    float* __restrict__ part_l, int n_chunks, int cap = 0, long long scratch_stride = 0) {
    attn_chunk_body<KV_MODE, true, false, false>(q, p, ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                                                 n_chunks, cap, scratch_stride);
}

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) STRATA_WAVES12 attn_chunk_slots_lc12_kernel(
    const float* __restrict__ q, QsaAttnLegacySlots ps, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc, float* __restrict__ part_m,
    float* __restrict__ part_l, int n_chunks, int cap, long long scratch_stride) {
    attn_chunk_body<KV_MODE, true, false, false>(q, ps.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale, part_acc,
                                                 part_m, part_l, n_chunks, cap, scratch_stride);
}

// Batch windows: query blockIdx.z attends over its own slot's pools (rows.p[z]); the default kernel otherwise.
template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) attn_chunk_rows_kernel(const float* q, QsaAttnPoolsRows rows,
                                                                  const int32_t* ids,
                                                                  const int32_t* step, int n_kv_heads,
                                                                  int page_size, float scale,
                                                                  float* part_acc,
                                                                  float* part_m,
                                                                  float* part_l, int n_chunks, int cap,
                                                                  long long scratch_stride) {
    attn_chunk_body<KV_MODE, false, false, false>(q, rows.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale,
                                                  part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

// One value of a cell's V row (dimension t) as attn_chunk_kernel's value loop reads it, per KV_MODE (the same expressions; the shared-scan kernel's
// loader: v0.2.23's chunk kernel has these lines inline).
template <int KV_MODE>
__device__ __forceinline__ float attn_load_v(const QsaAttnPools& p, long long row, int t) {
    if constexpr (KV_MODE == 0) {
        return __half2float(__ushort_as_half(p.v_pool[row * HD + t]));
    } else if constexpr (KV_MODE == 1) {
        const float sc = __half2float(__ushort_as_half(p.v_scale[row * (HD / KV_Q8_GROUP) + t / KV_Q8_GROUP]));
        return (float) p.v_q[row * HD + t] * sc;
    } else {   // modes 2 and 3: V is rotated Q4_0 (kv_q4.hpp)
        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
        const int b = t / QK4_0;
        const int rem = t % QK4_0;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + row * bytes_per_head) + b;
        const float d = __half2float(__ushort_as_half(blk->d));
        const int j = rem < 16 ? rem : (rem - 16);
        const uint8_t byte = blk->qs[j];
        const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
        return (float) nibble * d;
    }
}

// LEADS.md Part V row 6 (L3 + O8): STRATA_VERIFY_SHARED_SCAN=1 (opt-in, default off; exact by construction).  One block per
// (chunk, KV head, group of SSR = 4 consecutive verify rows).  Each row keeps its OWN chunk: the 64 cells of its own selection
// list, so every (row, head) partial (m, l, acc) is made from the same cells in the same order as attn_chunk_kernel's.  What is
// shared is the LOAD: the rows' chunk-j lists (ascending, unique, as qsa_block_topk returns them) are merged into their union,
// each union cell's K row is read once and scored for every row that holds it, and its V value is read once and added to every
// such row's accumulators.  attn_chunk_window_kernel (STRATA_ATTN_VWIN) shares only a cell that sits at the SAME index in the
// rows' lists, so one extra or missing cell in a row's selection (a different top-k block, the causal tail) misaligns the rest
// and the sharing is lost; the union does not care where a cell sits in a row's list.
// Exactness: the score of (row, cell) is the default's expression (8-term dot per lane, warp_sum, * scale); the softmax is the
// default's code on the row's own 64 slots (slot = index in the row's list, so the lane / lane + 32 sum order is unchanged); the
// value sum for a row visits its cells in its own ascending order (union order restricted to a row is that row's order) with the
// same fmaf.  A list that is not strictly ascending (unordered or repeated ids; the contract says ascending and unique) makes the
// block run with no sharing at all (every row item its own union entry, row after row): still exact, only not shared.
// LDS 64,768 bytes a block (dynamic; the attribute is set once per device and KV format), 256 threads; TEST_LEDGER.md T-1120.
constexpr int SSR = 4;                                   // rows a block serves
static_assert(SSR * CHUNK == THREADS, "one union item per thread");
constexpr int SS_SQ_B = SSR * G * HD * 4;                // query rows, 49,152
constexpr int SS_SP_B = SSR * G * CHUNK * 4;             // scores / probabilities, 12,288
constexpr int SS_UROW_B = SSR * CHUNK * 8;               // pool row of each union entry (-1 masked, -2 dead), 2,048
constexpr int SS_LI_B = SSR * SSR * CHUNK;               // [row][union entry] -> index in the row's list or -1, 1,024
constexpr int SS_VALID_B = SSR * CHUNK;                  // [row][slot] cell present and resident, 256
constexpr int SS_BYTES = SS_SQ_B + SS_SP_B + SS_UROW_B + SS_LI_B + SS_VALID_B;
static_assert(SS_BYTES <= 65536, "gfx1100 and sm_75 (opt-in) allow 64 KB of shared memory a block");

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) attn_chunk_shared_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                    const int32_t* __restrict__ ids,
                                                                    const int32_t* __restrict__ step, int n_kv_heads,
                                                                    int page_size, float scale,
                                                                    float* __restrict__ part_acc,
                                                                    float* __restrict__ part_m,
                                                                    float* __restrict__ part_l, int n_chunks, int cap,
                                                                    long long scratch_stride, int n_q) {
    extern __shared__ __align__(16) unsigned char ss_raw[];
    float(*sq)[G][HD] = reinterpret_cast<float(*)[G][HD]>(ss_raw);
    float(*sp)[G][CHUNK] = reinterpret_cast<float(*)[G][CHUNK]>(ss_raw + SS_SQ_B);
    long long* urow = reinterpret_cast<long long*>(ss_raw + SS_SQ_B + SS_SP_B);
    int8_t* li = reinterpret_cast<int8_t*>(ss_raw + SS_SQ_B + SS_SP_B + SS_UROW_B);   // [SSR][SSR * CHUNK]
    uint8_t* rvalid = reinterpret_cast<uint8_t*>(ss_raw + SS_SQ_B + SS_SP_B + SS_UROW_B + SS_LI_B);
    // the union build's scratch lives in the score tile (written only after the build): cell ids, leader flags, prefix counts
    int* cellv = reinterpret_cast<int*>(ss_raw + SS_SQ_B);                                   // [SSR][CHUNK]
    uint8_t* lead = reinterpret_cast<uint8_t*>(ss_raw + SS_SQ_B) + SSR * CHUNK * 4;          // [SSR][CHUNK]
    uint8_t* lcnt = lead + SSR * CHUNK;                                                      // [SSR][CHUNK + 8]
    const int chunk = (int) blockIdx.x, kvh = (int) blockIdx.y, z0 = (int) blockIdx.z * SSR;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int slot = kvh * n_chunks + chunk;
    int n_here[SSR];
    bool live[SSR];
    bool any = false;
#pragma unroll
    for (int rr = 0; rr < SSR; ++rr) {
        const int qz = z0 + rr;
        n_here[rr] = qz < n_q ? min(CHUNK, __ldg(step + (size_t) qz * kStepCount + kStepWidth) - c0) : 0;
        live[rr] = n_here[rr] > 0;
        any = any || live[rr];
        if (qz < n_q && !live[rr] && t < G) {   // attn_chunk_body's empty chunk
            part_m[(size_t) qz * (size_t) scratch_stride + slot * G + t] = -FLT_MAX;
            part_l[(size_t) qz * (size_t) scratch_stride + slot * G + t] = 0.0f;
        }
    }
    if (!any) return;   // (uniform over the block)
#pragma unroll
    for (int rr = 0; rr < SSR; ++rr) {
        if (!live[rr]) continue;
        const float* qq = q + (size_t) (z0 + rr) * (size_t) (n_kv_heads * G) * HD;
        for (int i = t; i < G * HD; i += THREADS) sq[rr][i / HD][i % HD] = qq[(size_t) (kvh * G) * HD + i];
    }
    // ---- the union of the rows' chunk lists: item t = (row irr, slot ii) ----
    const int irr = t / CHUNK, ii = t % CHUNK;
    int myv = 0x7fffffff;
    bool mylive = false;
    {
        int nh = 0;
#pragma unroll
        for (int rr = 0; rr < SSR; ++rr) nh = rr == irr ? n_here[rr] : nh;
        mylive = ii < nh;   // n_here is 0 for a dead row
        if (mylive) myv = ids[(size_t) (z0 + irr) * (size_t) cap + c0 + ii];
    }
    cellv[t] = myv;
    reinterpret_cast<int*>(li)[t] = -1;   // 256 ints = the 1,024 entries of li
    rvalid[t] = 0;
    __syncthreads();
    const bool unordered = __syncthreads_or((mylive && ii > 0 && myv <= cellv[t - 1]) ? 1 : 0) != 0;
    long long my_row = -1;
    if (mylive) {
        const long long page = (long long) p.page_table[myv / page_size];
        if (page >= 0) my_row = (page * n_kv_heads + kvh) * page_size + (myv % page_size);
        rvalid[t] = my_row >= 0 ? 1 : 0;
    }
    int U;
    if (unordered) {   // no sharing: entry t is item t; a dead item is a dead entry
        urow[t] = mylive ? my_row : -2;
        if (mylive) li[irr * (SSR * CHUNK) + t] = (int8_t) ii;
        U = SSR * CHUNK;
    } else {
        // leader = the lowest row that holds the cell; lcnt[r][i] = leaders among r's first i slots
        bool is_lead = mylive;
#pragma unroll
        for (int rr = 0; rr < SSR; ++rr) {
            if (rr >= irr || !is_lead) continue;
            int lo = 0, hi = CHUNK;   // lower bound of myv in row rr's (INT_MAX padded) list
            while (lo < hi) { const int mid = (lo + hi) >> 1; if (cellv[rr * CHUNK + mid] < myv) lo = mid + 1; else hi = mid; }
            if (lo < CHUNK && cellv[rr * CHUNK + lo] == myv) is_lead = false;
        }
        lead[t] = is_lead ? 1 : 0;
        __syncthreads();
        if (t < SSR) {
            uint8_t run = 0;
            lcnt[t * (CHUNK + 8)] = 0;
            for (int i = 0; i < CHUNK; ++i) { run = (uint8_t) (run + lead[t * CHUNK + i]); lcnt[t * (CHUNK + 8) + i + 1] = run; }
        }
        __syncthreads();
        U = 0;
#pragma unroll
        for (int rr = 0; rr < SSR; ++rr) U += lcnt[rr * (CHUNK + 8) + CHUNK];
        if (mylive) {
            int rank = 0;   // distinct cells below myv
#pragma unroll
            for (int rr = 0; rr < SSR; ++rr) {
                int lo = 0, hi = CHUNK;
                while (lo < hi) { const int mid = (lo + hi) >> 1; if (cellv[rr * CHUNK + mid] < myv) lo = mid + 1; else hi = mid; }
                rank += lcnt[rr * (CHUNK + 8) + lo];
            }
            li[irr * (SSR * CHUNK) + rank] = (int8_t) ii;
            if (is_lead) urow[rank] = my_row;
        }
    }
    __syncthreads();   // the build is done: the score tile is free
    for (int i = t; i < SSR * G * CHUNK; i += THREADS) (&sp[0][0][0])[i] = -FLT_MAX;
    __syncthreads();
    // scores: warp w takes union entries w, w + 8, ...; the K row is loaded once and scored for every row holding the cell
    for (int u = warp; u < U; u += WARPS) {
        const long long r = urow[u];
        if (r < 0) continue;   // masked (score stays -FLT_MAX, weight 0) or dead
        float k8[8];
        load8<KV_MODE>(p, false, r, lane * 8, k8);
#pragma unroll
        for (int rr = 0; rr < SSR; ++rr) {
            const int slot_i = li[rr * (SSR * CHUNK) + u];
            if (slot_i < 0) continue;
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[rr][h][lane * 8]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[rr][h][lane * 8 + 4]);
                float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                          k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                s = warp_sum(s);
                if (lane == 0) sp[rr][h][slot_i] = s * scale;
            }
        }
    }
    __syncthreads();
    // per (row, head) chunk max and exp-sum (attn_chunk_body's per-head code on the row's own 64 slots)
    for (int ph = warp; ph < SSR * G; ph += WARPS) {
        const int rr = ph / G, h = ph % G;
        if (!live[rr]) continue;
        const float a = sp[rr][h][lane], b = sp[rr][h][lane + 32];
        const float m = warp_max(fmaxf(a, b));
        const float ea = rvalid[rr * CHUNK + lane] ? __expf(a - m) : 0.0f;
        const float eb = rvalid[rr * CHUNK + lane + 32] ? __expf(b - m) : 0.0f;
        sp[rr][h][lane] = ea;
        sp[rr][h][lane + 32] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) {
            part_m[(size_t) (z0 + rr) * (size_t) scratch_stride + slot * G + h] = m;
            part_l[(size_t) (z0 + rr) * (size_t) scratch_stride + slot * G + h] = l;
        }
    }
    __syncthreads();
    // values: thread t owns dimension t for every row's 12 heads; a union entry's V value is loaded once
    float acc[SSR][G];
#pragma unroll
    for (int rr = 0; rr < SSR; ++rr)
#pragma unroll
        for (int h = 0; h < G; ++h) acc[rr][h] = 0.0f;
    for (int u = 0; u < U; ++u) {
        const long long r = urow[u];
        if (r < 0) continue;
        const float v = attn_load_v<KV_MODE>(p, r, t);
#pragma unroll
        for (int rr = 0; rr < SSR; ++rr) {
            const int slot_i = li[rr * (SSR * CHUNK) + u];
            if (slot_i < 0) continue;
#pragma unroll
            for (int h = 0; h < G; ++h) acc[rr][h] = fmaf(sp[rr][h][slot_i], v, acc[rr][h]);
        }
    }
#pragma unroll
    for (int rr = 0; rr < SSR; ++rr) {
        if (!live[rr]) continue;
        float* pa = part_acc + (size_t) (z0 + rr) * (size_t) scratch_stride;
#pragma unroll
        for (int h = 0; h < G; ++h) pa[((size_t) slot * G + h) * HD + t] = acc[rr][h];
    }
}
bool attn_shared_scan_on() {
    static const bool v = [] { const char* e = std::getenv("STRATA_VERIFY_SHARED_SCAN"); return e != nullptr && e[0] == '1' && e[1] == '\0'; }();
    return v;
}
// the launch; false (nothing launched) when the card will not give the kernel its 64 KB of shared memory (the caller runs the default kernels)
template <int KV_MODE>
bool launch_shared_scan(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int n_kv_heads, int page_size, float scale,
                        float* part_acc, float* part_m, float* part_l, int n_chunks, int cap, long long stride, int n_q, cudaStream_t st) {
    static bool attr[64] = {};
    static bool no[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    if (no[dev]) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(attn_chunk_shared_kernel<KV_MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, SS_BYTES) != cudaSuccess) {
            (void) cudaGetLastError();
            no[dev] = true;
            return false;
        }
        attr[dev] = true;
    }
    const dim3 g((unsigned) n_chunks, (unsigned) n_kv_heads, (unsigned) ((n_q + SSR - 1) / SSR));
    attn_chunk_shared_kernel<KV_MODE><<<g, THREADS, SS_BYTES, st>>>(q, pools, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, cap, stride, n_q);
    return true;
}

// LEADS.md A50 (verify-window attention, prefix K/V read once; the idea of q36's STRATA_ATTN_WINDOW,
// k_attn_window, after Asofwar/Strata-Turbo 6ebe841e2e / 540f801a9a, on the Flash-Next QSA verify kernel).
// STRATA_ATTN_VWIN=1 (opt-in, exact): one block per (chunk, KV head, group of NR = 2 consecutive queries) instead of one
// per (chunk, KV head, query).  The window's rows select from a largely common, position-sorted prefix, so at a cell
// index where the rows' selections name the same pool row, its K row (8 dims a lane) and V value are loaded once for
// both rows; where they differ each row loads its own.  Every (row, head)'s arithmetic is attn_chunk_body's default form
// (no lane-cell, swizzle or reduce12) in its order: the 8-term dot and warp_sum, * scale, -FLT_MAX for a masked cell,
// the warp max / __expf / warp_sum softmax over the same lanes, the fmaf value sum over the row's cells ascending.  So
// the partials are attn_chunk_kernel's bit for bit (qsa_merge_daily_parity, chunk kernel 3).  LDS 31 KB a block (NR 2).
template <int KV_MODE, int NR>
__global__ void __launch_bounds__(THREADS) attn_chunk_window_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                    const int32_t* __restrict__ ids,
                                                                    const int32_t* __restrict__ step, int n_kv_heads,
                                                                    int page_size, float scale,
                                                                    float* __restrict__ part_acc,
                                                                    float* __restrict__ part_m,
                                                                    float* __restrict__ part_l, int n_chunks, int cap,
                                                                    long long scratch_stride, int n_q) {
    __shared__ __align__(16) float sq[NR][G][HD];
    __shared__ float sp[NR][G][CHUNK];
    __shared__ long long srow[NR][CHUNK];
    const int chunk = (int) blockIdx.x, kvh = (int) blockIdx.y, z0 = (int) blockIdx.z * NR;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int slot = kvh * n_chunks + chunk;
    int n_here[NR];
    bool live[NR];
    bool any = false;
#pragma unroll
    for (int rr = 0; rr < NR; ++rr) {
        const int qz = z0 + rr;
        n_here[rr] = qz < n_q ? min(CHUNK, __ldg(step + (size_t) qz * kStepCount + kStepWidth) - c0) : 0;
        live[rr] = n_here[rr] > 0;
        any = any || live[rr];
        if (qz < n_q && !live[rr] && t < G) {   // attn_chunk_body's empty chunk
            part_m[(size_t) qz * (size_t) scratch_stride + slot * G + t] = -FLT_MAX;
            part_l[(size_t) qz * (size_t) scratch_stride + slot * G + t] = 0.0f;
        }
    }
    if (!any) return;   // (uniform over the block)
#pragma unroll
    for (int rr = 0; rr < NR; ++rr) {
        if (!live[rr]) continue;
        const float* qq = q + (size_t) (z0 + rr) * (size_t) (n_kv_heads * G) * HD;
        for (int i = t; i < G * HD; i += THREADS) sq[rr][i / HD][i % HD] = qq[(size_t) (kvh * G) * HD + i];
    }
    if (t < CHUNK) {
#pragma unroll
        for (int rr = 0; rr < NR; ++rr) {
            long long r = -1;
            if (live[rr] && t < n_here[rr]) {
                const int cell = ids[(size_t) (z0 + rr) * (size_t) cap + c0 + t];
                const long long page = (long long) p.page_table[cell / page_size];
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            srow[rr][t] = r;
        }
    }
    __syncthreads();
    // scores: warp w takes cells w, w + 8, ...; a K row already in k8 (the previous row's, same pool row) is not reloaded
    for (int c = warp; c < CHUNK; c += WARPS) {
        float k8[8];
        long long kr = -2;   // the pool row whose K is in k8 (-2: none yet)
#pragma unroll
        for (int rr = 0; rr < NR; ++rr) {
            if (!live[rr]) continue;
            const long long r = srow[rr][c];
            if (c >= n_here[rr] || r < 0) {
                if (lane < G) sp[rr][lane][c] = -FLT_MAX;
                continue;
            }
            if (r != kr) { load8<KV_MODE>(p, false, r, lane * 8, k8); kr = r; }
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[rr][h][lane * 8]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[rr][h][lane * 8 + 4]);
                float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                          k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                s = warp_sum(s);
                if (lane == 0) sp[rr][h][c] = s * scale;
            }
        }
    }
    __syncthreads();
    // per (row, head) chunk max and exp-sum: warp w takes pairs w, w + 8, ... (attn_chunk_body's per-head code)
    for (int ph = warp; ph < NR * G; ph += WARPS) {
        const int rr = ph / G, h = ph % G;
        if (!live[rr]) continue;
        const float a = sp[rr][h][lane], b = sp[rr][h][lane + 32];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here[rr] && srow[rr][lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here[rr] && srow[rr][lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        sp[rr][h][lane] = ea;
        sp[rr][h][lane + 32] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) {
            part_m[(size_t) (z0 + rr) * (size_t) scratch_stride + slot * G + h] = m;
            part_l[(size_t) (z0 + rr) * (size_t) scratch_stride + slot * G + h] = l;
        }
    }
    __syncthreads();
    // values: thread t owns dimension t for every row's 12 heads; a V value already loaded (same pool row) is reused
    float acc[NR][G];
#pragma unroll
    for (int rr = 0; rr < NR; ++rr)
#pragma unroll
        for (int h = 0; h < G; ++h) acc[rr][h] = 0.0f;
    int cmax = 0;
#pragma unroll
    for (int rr = 0; rr < NR; ++rr) cmax = max(cmax, live[rr] ? n_here[rr] : 0);
    for (int c = 0; c < cmax; ++c) {
        float v = 0.0f;
        long long vr = -2;
#pragma unroll
        for (int rr = 0; rr < NR; ++rr) {
            if (!live[rr] || c >= n_here[rr]) continue;
            const long long r = srow[rr][c];
            if (r < 0) continue;   // masked above, weight 0
            if (r != vr) { v = attn_load_v<KV_MODE>(p, r, t); vr = r; }
#pragma unroll
            for (int h = 0; h < G; ++h) acc[rr][h] = fmaf(sp[rr][h][c], v, acc[rr][h]);
        }
    }
#pragma unroll
    for (int rr = 0; rr < NR; ++rr) {
        if (!live[rr]) continue;
        float* pa = part_acc + (size_t) (z0 + rr) * (size_t) scratch_stride;
#pragma unroll
        for (int h = 0; h < G; ++h) pa[((size_t) slot * G + h) * HD + t] = acc[rr][h];
    }
}
bool attn_vwin_on() {
    static const bool v = [] { const char* e = std::getenv("STRATA_ATTN_VWIN"); return e != nullptr && e[0] == '1'; }();
    return v;
}
// LEADS.md Part O O8: STRATA_ATTN_VWIN_ROWS=4 (opt-in, bitwise, HIP only: the 62 KB of static shared memory is over the 48 KB a CUDA block may declare) -
// the verify-window kernel above with FOUR consecutive queries a block instead of two, so a pool row the rows' selections share is read once for four rows
// (the caminus authors' "a verify pass of T rows reads each key / value tile once for all rows").  Needs STRATA_ATTN_VWIN=1; any other value keeps 2.
int attn_vwin_rows() {
#if defined(__HIPCC__)
    static const int v = [] { const char* e = std::getenv("STRATA_ATTN_VWIN_ROWS"); return e != nullptr && e[0] == '4' && e[1] == '\0' ? 4 : 2; }();
    return v;
#else
    return 2;
#endif
}

#if !defined(__HIPCC__)
// Turing (INT8 pools): attn_chunk_kernel<1> bit for bit, rearranged for the SM's shared-memory pipe, which the
// default kernel saturates (its time grew with the queries even with the SMs half empty).  Three changes, none to an
// operand or the order of an operation:
//   - the lane's slice of the 12 query heads (8 dimensions each) is read from shared memory once, into registers,
//     instead of two 16-byte reads per head per cell (with a two-way bank conflict at lane * 8);
//   - the 12 heads' lane sums are reduced with reduce12_gfx906 (16 shuffles, each sum warp_sum's pairs) instead of
//     12 warp_sums (60 shuffles);
//   - the probabilities are stored cell-major, so the value loop reads a cell's 12 as three 16-byte broadcasts.
// RTX 2080 Ti, 2051 selected cells: 1 / 2 / 3 / 4 queries 51.6 / 78.5 / 110 / 146 -> 34.5 / 41.0 / 73.0 / 84.9 us
// (with the merge); 600 cells 45.9 / 74.6 / 105 / 137 -> 28.6 / 32.8 / 33.5 / 33.3 us.  STRATA_ATTN_V3=0 keeps the
// default kernel; =1 takes this one on any CUDA card.
__global__ void __launch_bounds__(THREADS) attn_chunk_q8_v3_kernel(const float* q_, QsaAttnPools p,
                                                                   const int32_t* ids_,
                                                                   const int32_t* step_, int n_kv_heads,
                                                                   int page_size, float scale, float* part_acc_,
                                                                   float* part_m_, float* part_l_,
                                                                   int n_chunks, int cap = 0, long long scratch_stride = 0) {
    pdl_trigger();
    pdl_wait();
    const float* STRATA_PDL_RESTRICT_SM90 q = q_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 ids = ids_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 step = step_;
    float* STRATA_PDL_RESTRICT_SM90 part_acc = part_acc_;
    float* STRATA_PDL_RESTRICT_SM90 part_m = part_m_;
    float* STRATA_PDL_RESTRICT_SM90 part_l = part_l_;
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];
    __shared__ __align__(16) float spt[CHUNK][G];   // cell-major: one cell's 12 heads are 3 float4
    __shared__ long long srow[CHUNK];
    const int n_ids = step[kStepWidth];
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    // stored with the gfx906 swizzle (the two float4 halves of lanes with bit 2 swapped): fewer conflicts on the one read
    for (int i = t; i < G * HD; i += THREADS) {
        const int d = i % HD;
        sq[i / HD][d ^ ((d >> 3) & 4)] = q[(size_t) (kvh * G) * HD + i];
    }
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    float qr[G][8];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const int qflip = lane & 4;
        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
        qr[h][0] = qa.x; qr[h][1] = qa.y; qr[h][2] = qa.z; qr[h][3] = qa.w;
        qr[h][4] = qb.x; qr[h][5] = qb.y; qr[h][6] = qb.z; qr[h][7] = qb.w;
    }
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) spt[c][lane] = -FLT_MAX;
            continue;
        }
        float k8[8];
        load8<1>(p, false, srow[c], lane * 8, k8);
        float part[16];
#pragma unroll
        for (int h = 0; h < G; ++h)
            part[h] = k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                      k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
#pragma unroll
        for (int h = G; h < 16; ++h) part[h] = 0.0f;
        const float score = reduce12_gfx906(part, lane);
        const int head = reduce12_head_of_lane(lane);
        if ((lane & 1) == 0 && head < G) spt[c][head] = score * scale;
    }
    __syncthreads();
    for (int h = warp; h < G; h += WARPS) {
        const float a = spt[lane][h], b = spt[lane + 32][h];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    for (int c = 0; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        const float sc = __half2float(__ushort_as_half(p.v_scale[srow[c] * (HD / KV_Q8_GROUP) + t / KV_Q8_GROUP]));
        const float v = Q8_CODE(p, p.v_q[srow[c] * HD + t]) * sc;
        fold_cell_v3<G>(acc, &spt[c][0], v);
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}
bool attn_v3_on() {
    static int on[16] = {};   // by device ordinal: 0 unknown, 1 yes, -1 no
    static const int env = [] { const char* v = std::getenv("STRATA_ATTN_V3"); return v ? (v[0] == '0' ? 0 : 1) : -1; }();
    if (env >= 0) return env == 1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (on[dev] == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        on[dev] = ok && strata::sm75_default(maj, mnr) ? 1 : -1;   // Turing only, with STRATA_SM75_PERF=1
    }
    return on[dev] > 0;
}
#endif

// PR #540 (sskver): the same attention with fewer shuffles and less shared-memory traffic, bit for bit the kernel
// above (same operands, same order); +7% prompt speed on a V100, where this kernel reads every prompt chunk.  It
// uses more registers (80 vs 38 on sm_70), so on CUDA it runs on cards below sm_75 only, and exists only in the
// experimental build (-DSTRATA_EXPERIMENTAL_SM60=ON).  HIP: built for wave32 cards (not the gfx906 wave64 backend) and
// run on gfx103x (RDNA2), with 8 cells per step and the butterfly's lane exchanges in registers (DPP / permlanex16)
// instead of ds_bpermute: there the score loop is bound by the LDS pipe (the q reads and ds_bpermute share it), not by
// occupancy - 8 cells per step at 7 waves/SIMD beat 1 cell at 9.  Every other card keeps exactly the kernel above.
// Fork (lab/upsync): built on every CUDA build too, for STRATA_ATTN_DAILY=1 (see daily_attn below).  With NC 2 and
// no DPP it is the Daily's (be4cf1c) attn_chunk_kernel line for line - the same reduce12 scores, the same cell-major
// probabilities and the same four-cell value fold - except that `spt` shares `sq`'s storage here (no arithmetic
// change).  Without the variable nothing selects it on a card at or above sm_75.
#if defined(STRATA_EXPERIMENTAL_SM60) || !defined(__HIPCC__) || !defined(STRATA_HIP_GFX906)
#define STRATA_ATTN_PRE75_BUILT 1
#endif
#if defined(STRATA_ATTN_PRE75_BUILT)
// A butterfly step's lane exchange, `M` = 1, 2, 4, 8 or 16.  DPP (HIP, wave32): in registers - DPP row_xmask within a
// 16-lane row, v_permlanex16 across the two rows - instead of ds_bpermute; the same value moves, so every sum is
// unchanged bit for bit.
template <bool DPP, int M> __device__ __forceinline__ float shfl_x(float v) {
#if defined(__HIPCC__)
    if constexpr (DPP) {
        const int x = __float_as_int(v);
        if constexpr (M == 16) return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210, 0xfedcba98, false, false));
        else return __int_as_float(__builtin_amdgcn_mov_dpp(x, 0x160 | M, 0xF, 0xF, false));   // row_xmask:M
    }
#endif
    return __shfl_xor_sync(0xffffffffu, v, M);
}
// warp_sum / warp_max with the same pairing order (xor 16, 8, 4, 2, 1)
template <bool DPP> __device__ __forceinline__ float warp_sum_x(float v) {
    v += shfl_x<DPP, 16>(v); v += shfl_x<DPP, 8>(v); v += shfl_x<DPP, 4>(v); v += shfl_x<DPP, 2>(v); v += shfl_x<DPP, 1>(v);
    return v;
}
template <bool DPP> __device__ __forceinline__ float warp_max_x(float v) {
    v = fmaxf(v, shfl_x<DPP, 16>(v)); v = fmaxf(v, shfl_x<DPP, 8>(v)); v = fmaxf(v, shfl_x<DPP, 4>(v));
    v = fmaxf(v, shfl_x<DPP, 2>(v)); v = fmaxf(v, shfl_x<DPP, 1>(v));
    return v;
}
// The 12 heads' lane sums (`part[12..15]` zero), reduce-scattered with warp_sum's pairing order (xor 16, 8, 4, 2, 1):
// every output adds the same two operands at every level, so each sum is bit for bit warp_sum's (float add commutes),
// for 16 shuffles instead of 12 x 5.  Lane l ends holding head head_of_lane(l); lanes l and l^1 agree.
template <bool DPP> __device__ __forceinline__ float reduce12(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + shfl_x<DPP, 16>(hi ? part[i] : part[i + 8]);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + shfl_x<DPP, 8>(hi ? r8[i] : r8[i + 4]);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + shfl_x<DPP, 4>(hi ? r4[i] : r4[i + 2]);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + shfl_x<DPP, 2>(hi2 ? r2[0] : r2[1]);
    return r1 + shfl_x<DPP, 1>(r1);
}
__device__ __forceinline__ int head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

// One V element of pool row `row`, dimension `d` (the value loop's own thread index), per KV format.
template <int KV_MODE>
__device__ __forceinline__ float load_v1(const QsaAttnPools& p, long long row, int d) {
    if constexpr (KV_MODE == 0) {
        return __half2float(__ushort_as_half(p.v_pool[row * HD + d]));
    } else if constexpr (KV_MODE == 1) {
        const float sc = __half2float(__ushort_as_half(p.v_scale[row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP]));
        return Q8_CODE(p, p.v_q[row * HD + d]) * sc;
    } else {   // modes 2 and 3: V is rotated Q4_0 (kv_q4.hpp); the caller rotates the output back
        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
        const int b = d / QK4_0;
        const int rem = d % QK4_0;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + row * bytes_per_head) + b;
        const float dd = __half2float(__ushort_as_half(blk->d));
        const int j = rem < 16 ? rem : (rem - 16);
        const uint8_t byte = blk->qs[j];
        const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
        return (float) nibble * dd;
    }
}

template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__device__ __forceinline__ void attn_chunk_pre75_body(const float* __restrict__ q, const QsaAttnPools& p,
                                                      const int32_t* __restrict__ ids,
                                                      const int32_t* __restrict__ step, int n_kv_heads,
                                                      int page_size, float scale, float* __restrict__ part_acc,
                                                      float* __restrict__ part_m, float* __restrict__ part_l,
                                                      int n_chunks, int cap, long long scratch_stride) {
    // batched form: query blockIdx.z, with its own q row, selection, step and scratch
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];     // 12 KB: this KV head's query heads (dead once the scores are done)
    __shared__ float sp[G][CHUNK];                // scores
    __shared__ long long srow[CHUNK];             // pool row of each cell (page, kv head, slot)
    // probabilities, cell-major: the value loop reads one cell's 12 as three float4.  They are first written after the
    // __syncthreads that ends the score phase, the last reader of sq, so they share its storage (64 x 12 of its 256 x 12
    // floats) and the block's shared memory stays what it was before the cell-major layout.
    float (*const spt)[G] = reinterpret_cast<float (*)[G]>(&sq[0][0]);
    static_assert(CHUNK * G <= G * HD, "spt must fit in sq");
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            // a block the KV streaming could not make resident keeps page -1 (ctl[3]); its cells are masked
            // (score -FLT_MAX, weight 0) instead of being read from before the pool.
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    // scores: each warp takes cells warp, warp+8, ...; each lane holds 8 of the 256 dimensions.  NC cells per step
    // (warp + 8 * (i + j)): a lane's q slice comes out of shared memory once for all of them, which cuts the traffic
    // that bounds this phase (24 x 16 B per lane per cell, against the FMAs) by NC; every dot product is the same
    // expression as for a single cell, so the scores are unchanged.
    constexpr int NC = NC_;   // CUDA 2 (4 measured slower on a V100: the registers cost occupancy); HIP gfx103x 8
    const int hd = head_of_lane(lane);
    for (int i = 0; i < CHUNK / WARPS; i += NC) {
        int cc[NC];
        bool all_ok = true;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            cc[j] = warp + WARPS * (i + j);
            all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
        }
        if (all_ok) {
            float kk[NC][8];
#pragma unroll
            for (int j = 0; j < NC; ++j) load8<KV_MODE>(p, false, srow[cc[j]], lane * 8, kk[j]);
            float pp[NC][16];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
#pragma unroll
                for (int j = 0; j < NC; ++j)
                    pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                               kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
#pragma unroll
                for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                const float sj = reduce12<DPP_>(pp[j], lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj * scale;
            }
        } else {
            for (int k = 0; k < NC; ++k) {   // a masked or out-of-range cell in the group: one cell at a time
                const int c = cc[k];
                if (c >= n_here || srow[c] < 0) {
                    if (lane < G) sp[lane][c] = -FLT_MAX;
                    continue;
                }
                float k8[8];
                load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
                float part[16];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                    part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
#pragma unroll
                for (int h = G; h < 16; ++h) part[h] = 0.0f;
                const float s = reduce12<DPP_>(part, lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
            }
        }
    }
    __syncthreads();
    // per-head chunk max and exp-sum: warp w handles heads w and w+8.
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max_x<DPP_>(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum_x<DPP_>(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    // values: thread t owns dimension t for all 12 heads.
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    // One cell's 12 weights (three broadcast float4 loads) into the 12 accumulators; the cells are folded in
    // ascending order, so the sums are the plain loop's, bit for bit.
    const auto fold = [&](int c, float v) {
        fold_cell<G>(acc, spt[c], v);
    };
    int c = 0;
    // four cells at a time with their V loads issued together (the loop was one dependent load chain per cell);
    // a group holding a masked cell (page -1, rare) leaves this loop and the scalar one below finishes the chunk.
    for (; c + 4 <= n_here; c += 4) {
        const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
        if ((r0 | r1 | r2 | r3) < 0) break;
        const float v0 = load_v1<KV_MODE>(p, r0, t), v1 = load_v1<KV_MODE>(p, r1, t);
        const float v2 = load_v1<KV_MODE>(p, r2, t), v3 = load_v1<KV_MODE>(p, r3, t);
        fold(c, v0);
        fold(c + 1, v1);
        fold(c + 2, v2);
        fold(c + 3, v3);
    }
    for (; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        fold(c, load_v1<KV_MODE>(p, srow[c], t));
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_kernel_pre75(const float* __restrict__ q, QsaAttnPools p,
                                                                   const int32_t* __restrict__ ids,
                                                                   const int32_t* __restrict__ step, int n_kv_heads,
                                                                   int page_size, float scale,
                                                                   float* __restrict__ part_acc,
                                                                   float* __restrict__ part_m,
                                                                   float* __restrict__ part_l, int n_chunks,
                                                                   int cap = 0, long long scratch_stride = 0) {
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_>(q, p, ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                                              n_chunks, cap, scratch_stride);
}

// Multi-slot batched form of attn_chunk_kernel_pre75: query blockIdx.z attends over ps.p[blockIdx.z]
// with the exact pre75 arithmetic and accumulation order (bitwise identical to per-query attn_chunk_kernel_pre75).
template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots_pre75_kernel(
    const float* __restrict__ q, QsaAttnLegacySlots ps, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc,
    float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int cap, long long scratch_stride) {
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_>(q, ps.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale, part_acc,
                                              part_m, part_l, n_chunks, cap, scratch_stride);
}

template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots64_pre75_kernel(
    const float* __restrict__ q, STRATA_ATTN_GRID_CONSTANT QsaAttnSlotPtrs64 ps, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc,
    float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int cap, long long stride) {
    const QsaAttnPools p = unpack_attn_slot<KV_MODE>(ps.p[blockIdx.z]);
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_>(q, p, ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                                              n_chunks, cap, stride);
}

// Per-row batched form of attn_chunk_kernel_pre75 (STRATA_BATCH_ATTN_ROWS=1 with STRATA_ATTN_DAILY=1).
template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_rows_pre75_kernel(
    const float* __restrict__ q, QsaAttnPoolsRows rows, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc,
    float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int cap, long long scratch_stride) {
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_>(q, rows.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale, part_acc,
                                              part_m, part_l, n_chunks, cap, scratch_stride);
}
#endif  // STRATA_ATTN_PRE75_BUILT

__global__ void __launch_bounds__(HD) attn_merge_kernel(const float* part_acc_,
                                                        const float* part_m_,
                                                        const float* part_l_, int n_chunks,
                                                        float* attn_, long long scratch_stride = 0) {
    pdl_trigger();
    pdl_wait();
    const float* STRATA_PDL_RESTRICT_SM90 part_acc = part_acc_;
    const float* STRATA_PDL_RESTRICT_SM90 part_m = part_m_;
    const float* STRATA_PDL_RESTRICT_SM90 part_l = part_l_;
    float* STRATA_PDL_RESTRICT_SM90 attn = attn_;
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    const int h = blockIdx.x;                 // global query head
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    float M = -FLT_MAX;
    for (int c = 0; c < n_chunks; ++c) M = fmaxf(M, part_m[(kvh * n_chunks + c) * G + hl]);
    float L = 0.0f, acc = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const int slot = kvh * n_chunks + c;
        const float m = part_m[slot * G + hl];
        if (m == -FLT_MAX) continue;
        const float w = __expf(m - M);
        L = fmaf(part_l[slot * G + hl], w, L);
        acc = fmaf(part_acc[((size_t) slot * G + hl) * HD + d], w, acc);
    }
    attn[(size_t) h * HD + d] = L > 0.0f ? acc / L : 0.0f;
}

// attn_merge_kernel's arithmetic in the same chunk order, with two changes that leave every output bit as it was
// (the Daily's 3effa9d5, from Hardin22; qsa_merge_daily_parity compares the two kernels on the same partials, all four
// KV formats):
//
// (1) Bounded by the width.  The chunk kernel writes m = -FLT_MAX, l = 0 for every chunk with c0 >= step[kStepWidth]
//     (its `n_here <= 0` exit) and the merge skips exactly those, so it can stop at n_act = ceil(width / CHUNK):
//     fmaxf with -FLT_MAX never changes M, and a skipped chunk never touches L or acc.  The drafter's merge walks its
//     whole capacity (--mtp-window 32768: 512 chunks) at every context, where a short context fills one or two.
// (2) Loads batched.  attn_merge_kernel loads part_l / part_acc behind its `m == -FLT_MAX` branch, so the compiler
//     issues each chunk's l and acc loads inside that chunk's branch: a few dependent L2 round trips per chunk.  Here
//     the m, l and acc of U chunks are loaded first, guarded only by the chunk index, then consumed in chunk order.
//     The skip is a select on the loaded m instead of a branch, so the loads cannot move back behind it.  The values
//     selected are the very fmaf's attn_merge_kernel computes (same operands, same order), and a skipped chunk leaves
//     L and acc as they were, as its `continue` does.
constexpr int kMergeU = 16;

template <int U, bool TAIL>
__device__ __forceinline__ void merge_max_block(const float* STRATA_PDL_RESTRICT_SM90 pm, int c0, int n_act, float& M) {
    float mm[U];
#pragma unroll
    for (int u = 0; u < U; ++u) mm[u] = (!TAIL || c0 + u < n_act) ? pm[(size_t) (c0 + u) * G] : -FLT_MAX;
#pragma unroll
    for (int u = 0; u < U; ++u)
        if (!TAIL || c0 + u < n_act) M = fmaxf(M, mm[u]);
}

template <int U, bool TAIL>
__device__ __forceinline__ void merge_sum_block(const float* STRATA_PDL_RESTRICT_SM90 pm, const float* STRATA_PDL_RESTRICT_SM90 pl,
                                                const float* STRATA_PDL_RESTRICT_SM90 pa, int c0, int n_act, float M, float& L,
                                                float& acc) {
    float mm[U], ll[U], aa[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const bool in = !TAIL || c0 + u < n_act;
        mm[u] = in ? pm[(size_t) (c0 + u) * G] : -FLT_MAX;
        ll[u] = in ? pl[(size_t) (c0 + u) * G] : 0.0f;
        aa[u] = in ? pa[(size_t) (c0 + u) * G * HD] : 0.0f;
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const float w = __expf(mm[u] - M);
        const float L_next = fmaf(ll[u], w, L);
        const float acc_next = fmaf(aa[u], w, acc);
        const bool live = !(mm[u] == -FLT_MAX);   // attn_merge_kernel: `if (m == -FLT_MAX) continue;`
        L = live ? L_next : L;
        acc = live ? acc_next : acc;
    }
}

template <int U>
__global__ void __launch_bounds__(HD) attn_merge_v2_kernel(const float* part_acc_,
                                                           const float* part_m_,
                                                           const float* part_l_, int n_chunks,
                                                           const int32_t* steps_,
                                                           float* attn_, long long scratch_stride = 0) {
    pdl_trigger();
    pdl_wait();
    const float* STRATA_PDL_RESTRICT_SM90 part_acc = part_acc_;
    const float* STRATA_PDL_RESTRICT_SM90 part_m = part_m_;
    const float* STRATA_PDL_RESTRICT_SM90 part_l = part_l_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 steps = steps_;
    float* STRATA_PDL_RESTRICT_SM90 attn = attn_;
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    // the step record the chunk kernel read for this query (attn_chunk_kernel: step + blockIdx.z * kStepCount)
    const int width = steps[(size_t) blockIdx.y * kStepCount + kStepWidth];
    const int n_act = width > 0 ? min(n_chunks, (width - 1) / CHUNK + 1) : 0;
    const int h = blockIdx.x;                 // global query head
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    // chunk c of this head: part_m / part_l [(kvh * n_chunks + c) * G + hl], part_acc [that * HD + d]
    const size_t base = (size_t) kvh * (size_t) n_chunks * G + (size_t) hl;
    const float* pm = part_m + base;
    const float* pl = part_l + base;
    const float* pa = part_acc + base * HD + (size_t) d;
    const int n_full = n_act - n_act % U;
    float M = -FLT_MAX;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_max_block<U, false>(pm, c0, n_act, M);
    if (n_full < n_act) merge_max_block<U, true>(pm, n_full, n_act, M);
    float L = 0.0f, acc = 0.0f;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_sum_block<U, false>(pm, pl, pa, c0, n_act, M, L, acc);
    if (n_full < n_act) merge_sum_block<U, true>(pm, pl, pa, n_full, n_act, M, L, acc);
    attn[(size_t) h * HD + d] = L > 0.0f ? acc / L : 0.0f;
}

#if defined(STRATA_HIP_GFX906)
// The compat backend can target other architectures. Check the calling thread's current device,
// caching only its last ordinal so a layer split or another thread cannot reuse the wrong answer.
bool query_swizzle_gfx906_device() {
    static thread_local int cached_device = -1;
    static thread_local bool cached_supported = false;
    int device = -1;
    if (hipGetDevice(&device) != hipSuccess || device < 0) {
        cached_device = -1;
        cached_supported = false;
        (void) hipGetLastError();
        return false;
    }
    if (device != cached_device) {
        cached_device = -1;
        cached_supported = false;
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, device) != hipSuccess) {
            (void) hipGetLastError();
            return false;
        }
        cached_supported = gfx_arch_is(prop.gcnArchName, "gfx906") && prop.warpSize == 64;
        cached_device = device;
    }
    return cached_supported;
}
#endif

// Fork (lab/upsync): STRATA_ATTN_DAILY=1 runs the Daily's (be4cf1c) decode attention on every CUDA card: the chunk
// pass on PR #540's kernel (attn_chunk_kernel_pre75<M, 2, false>, the Daily's attn_chunk_kernel), bit for bit the
// default kernel's partials.  CUDA only; unset or anything but "1" keeps upstream 0.1.42's kernels.
// STRATA_ATTN_PRE75=0 still turns the chunk kernel off (A/B).
// 147-verify: unset, it is on for a compute capability 12.0 card (sm120_series.hpp; RTX PRO 5000, a 4-token verify round
// -2.6%, bitwise); STRATA_ATTN_DAILY=0 (anything but "1") keeps upstream's kernels there too.
[[maybe_unused]] bool daily_attn() {
#if defined(__HIPCC__)
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_ATTN_DAILY");
        if (v == nullptr) return -1;
        return v[0] == '1' && v[1] == '\0' ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = ok && strata::sm12x_default(maj, mnr, strata::kGb10AttnDaily) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
}

#if defined(STRATA_ATTN_PRE75_BUILT)
// CUDA: the current device is below sm_75 (experimental build) or STRATA_ATTN_DAILY=1 (any card); HIP: it is gfx103x
// (per device: a layer split can mix cards).
// STRATA_ATTN_PRE75=0 turns PR #540's kernel off (A/B); on HIP =1 also runs it on another wave32 card.
bool pre75_attn() {
    static const int env = [] {
        const char* e = std::getenv("STRATA_ATTN_PRE75");
        return e == nullptr ? -1 : e[0] == '0' ? 0 : e[0] == '1' ? 1 : -1;
    }();
    if (env == 0) return false;
#if !defined(__HIPCC__) && !defined(STRATA_EXPERIMENTAL_SM60)
    return daily_attn();   // the ready-made engine: upstream's attn_chunk_kernel unless STRATA_ATTN_DAILY=1
#else
#if !defined(__HIPCC__)
    if (daily_attn()) return true;
#endif
    static int cc[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
#if defined(__HIPCC__)
    if (cc[dev] == 0) {   // 2: gfx103x, 1: another card
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) { (void) hipGetLastError(); return false; }
        cc[dev] = std::strncmp(prop.gcnArchName, "gfx103", 6) == 0 ? 2 : 1;
    }
    return env == 1 || cc[dev] == 2;
#else
    if (cc[dev] == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cc[dev] = 10 * major + minor;
    }
    return cc[dev] < 75;
#endif
#endif  // ready-made CUDA engine
}
// `PRE` picks PR #540's kernel; the environment's choice is STRATA_ATTN_CHUNK.
#if defined(__HIPCC__)
// STRATA_ATTN_PRE75_NC=1 / 2 / 4 (test knob, android-imdad caa9b00115; bitwise; opt-in, default off): PR #540's kernel with that
// many cells a step instead of 8 - fewer registers, more waves.  Every cell's dot product and reduce12 are the same expression
// in the grouped and the one-cell path, so the scores and partials are bit for bit the same.  Read once; unset or any
// other value keeps 8 (the kernel this file always ran).  Only acts where PR #540's kernel runs (gfx103x, or
// STRATA_ATTN_PRE75=1).
int pre75_nc() {
    static const int nc = [] {
        const char* v = std::getenv("STRATA_ATTN_PRE75_NC");
        const int n = v ? std::atoi(v) : 8;
        return n == 1 || n == 2 || n == 4 ? n : 8;
    }();
    return nc;
}
#define STRATA_ATTN_CHUNK_SEL(M, PRE) (!(PRE) ? attn_chunk_kernel<M>                                              \
                                       : pre75_nc() == 4 ? attn_chunk_kernel_pre75<M, 4, true>                  \
                                       : pre75_nc() == 2 ? attn_chunk_kernel_pre75<M, 2, true>                  \
                                       : pre75_nc() == 1 ? attn_chunk_kernel_pre75<M, 1, true>                  \
                                                         : attn_chunk_kernel_pre75<M, 8, true>)
#else
#define STRATA_ATTN_CHUNK_SEL(M, PRE) ((PRE) ? attn_chunk_kernel_pre75<M> : attn_chunk_kernel<M>)
#endif
#define STRATA_ATTN_CHUNK(M) STRATA_ATTN_CHUNK_SEL(M, pre75_attn())
#else
#define STRATA_ATTN_CHUNK_SEL(M, PRE) attn_chunk_kernel<M>
#define STRATA_ATTN_CHUNK(M) attn_chunk_kernel<M>
#endif

#if defined(STRATA_ATTN_PRE75_BUILT)
// Opt-in (default OFF): unlock batched multi-slot / multi-row pre75 attention when STRATA_ATTN_DAILY=1 / pre75_attn()
// is active. Explicit STRATA_ATTN_PRE75_SLOTS=0/1 wins; otherwise follows STRATA_BATCH_QSA_STREAM_OPT or STRATA_QSA_ATTN_BATCH64=1.
bool pre75_slots_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ATTN_PRE75_SLOTS");
        if (v != nullptr) return std::atoi(v) != 0;
        const char* b = std::getenv("STRATA_BATCH_QSA_STREAM_OPT");
        if (b != nullptr && std::atoi(b) != 0) return true;
        const char* w = std::getenv("STRATA_QSA_ATTN_BATCH64");
        return w != nullptr && w[0] == '1' && w[1] == '\0';
    }();
    return on;
}
#endif
// STRATA_ATTN_LANECELL_W12=1: the lane-cell chunk kernels under amdgpu_waves_per_eu(12) (attn_chunk_lc12_kernel); only with LANECELL
bool lane_cell_w12() {
    static const bool on = [] { const char* v = std::getenv("STRATA_ATTN_LANECELL_W12"); return v && v[0] == '1'; }();
    return on;
}

// S25: STRATA_ATTN_LANECELL=1 - the score phase one cell per thread (bit-identical scores, no shuffle reductions)
bool lane_cell_attn() {
    static const bool on = [] { const char* v = std::getenv("STRATA_ATTN_LANECELL"); return v && v[0] == '1'; }();
    return on;
}

// 0 fp16, 1 int8, 2 q4_0, 3 int8 K with q4_0 V
int attn_kv_mode(const QsaAttnPools& p) {
    return p.k_q4 != nullptr ? 2 : (p.k_q != nullptr && p.v_q4 != nullptr ? 3 : (p.k_q != nullptr ? 1 : 0));
}

// STRATA_ATTN_MERGE_V2: 1 merges with attn_merge_v2_kernel, 0 with attn_merge_kernel.  Unset it follows
// STRATA_ATTN_DAILY (the Daily had it on by default on NVIDIA), so upstream's merger stays the default.
int attn_merge_v2() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_ATTN_MERGE_V2");
        return v != nullptr && *v != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    return env >= 0 ? env : (daily_attn() ? 1 : 0);
}

// the merge of `n_q` queries' partials: v2 = 0 attn_merge_kernel, 1 attn_merge_v2_kernel (bitwise the same output)
void launch_merge(int v2, const float* part_acc, const float* part_m, const float* part_l, int n_chunks,
                  const int32_t* steps, float* attn, long long stride, unsigned n_head, unsigned n_q, cudaStream_t st) {
    strata::dispatch::served(v2 ? "attn.decode.merge_v2" : "attn.decode.merge");
    if (v2)
        launch_pdl(attn_merge_v2_kernel<kMergeU>, dim3(n_head, n_q), dim3(HD), 0, st, part_acc, part_m, part_l,
                   n_chunks, steps, attn, stride);
    else
        launch_pdl(attn_merge_kernel, dim3(n_head, n_q), dim3(HD), 0, st, part_acc, part_m, part_l, n_chunks, attn,
                   stride);
}

// LEADS.md Part O O9: STRATA_QSA_SPLIT_GRID=N - the chunk pass with about N workgroups in all (qsa_split.hpp); unset / 0 the default grid
int64_t qsa_split_grid_target() {
    static const int64_t v = qsa_split_target(std::getenv("STRATA_QSA_SPLIT_GRID"));
    return v;
}
// the split kernels' launch for kv_mode `m`, `blocks` blocks per (kv head, query)
void launch_chunk_split(int m, int blocks, int64_t n_q, int n_chunks, const float* q, const QsaAttnPools& pools, const int32_t* ids,
                        const int32_t* steps, const QsaShapes& s, float scale, float* part_acc, float* part_m, float* part_l, int64_t cap,
                        long long stride, bool lane_cell, cudaStream_t st) {
    strata::dispatch::served(lane_cell ? "attn.decode.chunk_split.lanecell" : "attn.decode.chunk_split");
    const dim3 g((unsigned) blocks, (unsigned) s.n_head_kv, (unsigned) n_q);
#define STRATA_ATTN_SPLIT(M, LC) attn_chunk_split_kernel<M, LC><<<g, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
    if (lane_cell) {
        if (m == 3) STRATA_ATTN_SPLIT(3, true);
        else if (m == 2) STRATA_ATTN_SPLIT(2, true);
        else if (m == 1) STRATA_ATTN_SPLIT(1, true);
        else STRATA_ATTN_SPLIT(0, true);
    } else {
        if (m == 3) STRATA_ATTN_SPLIT(3, false);
        else if (m == 2) STRATA_ATTN_SPLIT(2, false);
        else if (m == 1) STRATA_ATTN_SPLIT(1, false);
        else STRATA_ATTN_SPLIT(0, false);
    }
#undef STRATA_ATTN_SPLIT
}

// qsa_decode_attn_batch's chunk pass: `n_q` queries' partials into `scratch` (one stride each).  `kernel` < 0 is the
// environment's choice (lane cell, gfx906 swizzle, STRATA_ATTN_DAILY / PR #540); 0 is attn_chunk_kernel and 1 PR #540's
// kernel where it is built (the parity harness: never the environment).
// LEADS.md "LongSpec/Hybrid Tree: verify rows read prefix KV once" (LongSpec arXiv 2502.17421, Hybrid Tree attention: the
// window's rows share the prefix, so its KV should come from DRAM once, not once per row).  STRATA_ATTN_QMAJOR=1 (opt-in):
// attn_chunk_kernel's blocks launched query-fastest, grid (n_q, n_chunks, n_kv_heads) - the window's rows' blocks for one
// chunk of their (largely common, position-sorted) selections run side by side and read the same K/V rows through L2 /
// the Infinity Cache instead of each row streaming the whole selection on its own.  The same body, the same partials:
// bitwise attn_chunk_kernel (qsa_merge_daily_parity, chunk kernel 2).
template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) attn_chunk_qmajor_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                    const int32_t* __restrict__ ids,
                                                                    const int32_t* __restrict__ step, int n_kv_heads,
                                                                    int page_size, float scale,
                                                                    float* __restrict__ part_acc,
                                                                    float* __restrict__ part_m,
                                                                    float* __restrict__ part_l, int n_chunks, int cap,
                                                                    long long scratch_stride) {
    attn_chunk_body<KV_MODE, false, false, false, true>(q, p, ids, step, n_kv_heads, page_size, scale, part_acc, part_m,
                                                        part_l, n_chunks, cap, scratch_stride);
}
bool attn_qmajor_on() {
    static const bool v = [] { const char* e = std::getenv("STRATA_ATTN_QMAJOR"); return e != nullptr && e[0] == '1'; }();
    return v;
}

void launch_chunks_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                         int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, cudaStream_t st, int kernel) {
    strata::dispatch::served("attn.decode.chunks_batch");
    // pancake: STRATA_ATTN_WMMA=1 - the chunk pass on gfx11 matrix cores (qsa_decode_attn_wmma.hpp; int8, q4_0, K8V4)
    if (kernel < 0 && qsa_decode_attn_wmma_on() && qsa_decode_attn_wmma_chunks(q, pools, ids, steps, cap, s, scratch, n_q, st))
        return;
    const int kv_mode = pools.k_q4 != nullptr ? 2 : (pools.k_q != nullptr && pools.v_q4 != nullptr ? 3
                        : (pools.k_q != nullptr ? 1 : 0));
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    // per query: [acc: n_chunks*n_head*HD][m: n_chunks*n_head][l: n_chunks*n_head], all offsets from one stride
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
#if defined(STRATA_ATTN_PRE75_BUILT)
    const bool pre = kernel < 0 ? pre75_attn() : kernel == 1;
#endif
    // S25: STRATA_ATTN_LANECELL=1 - the score phase one cell per thread (bit-identical scores, no shuffle reductions)
    const bool lane_cell = kernel < 0 && lane_cell_attn();
#if defined(STRATA_HIP_GFX906)
    static const bool query_swizzle = [] {
        const char* v = std::getenv("STRATA_GFX906_ATTN_QUERY_SWIZZLE"); return v && v[0] == '1';
    }();
    const bool use_query_swizzle = kernel < 0 && query_swizzle && !lane_cell && kv_mode == 1 &&
                                   query_swizzle_gfx906_device();
    static const bool query_swizzle_trace = std::getenv("STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE") != nullptr;
    static thread_local bool query_swizzle_said = false;
    if (query_swizzle_trace && !query_swizzle_said) {
        query_swizzle_said = true;
        std::fprintf(stderr, "strata attn-query-swizzle: active=%d nq=%lld cap=%lld kv_mode=%d lane_cell=%d\n",
                     use_query_swizzle, (long long) n_q, (long long) cap, kv_mode, lane_cell);
    }
#endif
    // STRATA_ATTN_VWIN=1 (opt-in, bitwise; LEADS.md A50): two queries a block, a shared pool row's K / V read
    // once for both (attn_chunk_window_kernel); kernel 3 = the parity harness's name for it.  It stands aside where
    // the other chunk variants do, and is asked first.
    {
        bool vwin = kernel == 3 || kernel == 5;   // 5: the parity harness's name for the 4-row form (HIP)
        if (kernel < 0 && n_q > 1 && attn_vwin_on() && !lane_cell) {
            vwin = true;
#if defined(STRATA_ATTN_PRE75_BUILT)
            if (pre) vwin = false;
#endif
#if defined(STRATA_HIP_GFX906)
            if (use_query_swizzle) vwin = false;
#endif
#if !defined(__HIPCC__)
            if (kv_mode == 1 && attn_v3_on()) vwin = false;
#endif
        }
        if (vwin) {
#if defined(__HIPCC__)
            const int vnr = kernel == 5 ? 4 : kernel < 0 ? attn_vwin_rows() : 2;
            if (vnr == 4) {
                const dim3 g4((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) ((n_q + 3) / 4));
#define STRATA_ATTN_VW4(M) attn_chunk_window_kernel<M, 4><<<g4, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride, (int) n_q)
                if (kv_mode == 3) STRATA_ATTN_VW4(3);
                else if (kv_mode == 2) STRATA_ATTN_VW4(2);
                else if (kv_mode == 1) STRATA_ATTN_VW4(1);
                else STRATA_ATTN_VW4(0);
#undef STRATA_ATTN_VW4
                return;
            }
#endif
            const dim3 gw((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) ((n_q + 1) / 2));
#define STRATA_ATTN_VW(M) attn_chunk_window_kernel<M, 2><<<gw, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride, (int) n_q)
            if (kv_mode == 3) STRATA_ATTN_VW(3);
            else if (kv_mode == 2) STRATA_ATTN_VW(2);
            else if (kv_mode == 1) STRATA_ATTN_VW(1);
            else STRATA_ATTN_VW(0);
#undef STRATA_ATTN_VW
            return;
        }
    }
    // LEADS.md Part V row 6 (L3 + O8): STRATA_VERIFY_SHARED_SCAN=1 (opt-in, bitwise; kernel 6 = the parity harness's name for it): four rows a block,
    // the union of the rows' chunk lists scanned once (attn_chunk_shared_kernel).  Unset: this block does nothing.
    {
        bool shared = kernel == 6;
        if (kernel < 0 && n_q > 1 && attn_shared_scan_on() && !lane_cell) {
            shared = true;
#if defined(STRATA_ATTN_PRE75_BUILT)
            if (pre) shared = false;
#endif
#if defined(STRATA_HIP_GFX906)
            if (use_query_swizzle) shared = false;
#endif
#if !defined(__HIPCC__)
            if (kv_mode == 1 && attn_v3_on()) shared = false;
#endif
        }
        if (shared) {
#define STRATA_ATTN_SS(M) launch_shared_scan<M>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride, (int) n_q, st)
            const bool ran = kv_mode == 3 ? STRATA_ATTN_SS(3) : kv_mode == 2 ? STRATA_ATTN_SS(2) : kv_mode == 1 ? STRATA_ATTN_SS(1) : STRATA_ATTN_SS(0);
#undef STRATA_ATTN_SS
            if (ran) return;
        }
    }
    {
        // LEADS.md Part O O9: STRATA_QSA_SPLIT_GRID=N (opt-in, bitwise); kernel 4 = the parity harness's name for it (3 blocks per (kv head, query), so the loop
        // runs several chunks).  It stands aside where VWIN / QMAJOR ran above, and where another chunk kernel is chosen below (PR #540's, the Turing v3,
        // the gfx906 swizzle).
        int split_blocks = kernel == 4 ? (n_chunks > 3 ? 3 : 0) : kernel < 0 ? qsa_split_blocks(qsa_split_grid_target(), s.n_head_kv, n_q, n_chunks) : 0;
#if defined(STRATA_ATTN_PRE75_BUILT)
        if (pre) split_blocks = 0;
#endif
#if defined(STRATA_HIP_GFX906)
        if (use_query_swizzle) split_blocks = 0;
#endif
#if !defined(__HIPCC__)
        if (kernel < 0 && kv_mode == 1 && attn_v3_on()) split_blocks = 0;
#endif
        if (split_blocks > 0) {
            launch_chunk_split(kv_mode, split_blocks, n_q, n_chunks, q, pools, ids, steps, s, scale, part_acc, part_m, part_l, cap, stride, lane_cell, st);
            return;
        }
    }
    // STRATA_ATTN_QMAJOR=1 (opt-in, bitwise; LEADS.md "LongSpec/Hybrid Tree"): the default chunk kernel's blocks, query
    // fastest (attn_chunk_qmajor_kernel); kernel 2 = the parity harness's name for it.  Where another variant would run
    // (lane-cell, the pre-sm_75 kernel, the Turing v3 kernel, the gfx906 swizzle) the switch stands aside.
    {
        bool qmajor = kernel == 2;
        if (kernel < 0 && n_q > 1 && attn_qmajor_on() && !lane_cell) {
            qmajor = true;
#if defined(STRATA_ATTN_PRE75_BUILT)
            if (pre) qmajor = false;
#endif
#if defined(STRATA_HIP_GFX906)
            if (use_query_swizzle) qmajor = false;
#endif
#if !defined(__HIPCC__)
            if (kv_mode == 1 && attn_v3_on()) qmajor = false;
#endif
        }
        if (qmajor) {
            const dim3 gq((unsigned) n_q, (unsigned) n_chunks, (unsigned) s.n_head_kv);
#define STRATA_ATTN_QM(M) attn_chunk_qmajor_kernel<M><<<gq, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
            if (kv_mode == 3) STRATA_ATTN_QM(3);
            else if (kv_mode == 2) STRATA_ATTN_QM(2);
            else if (kv_mode == 1) STRATA_ATTN_QM(1);
            else STRATA_ATTN_QM(0);
#undef STRATA_ATTN_QM
            return;
        }
    }
#define STRATA_ATTN_LC(M) do { if (lane_cell_w12() && (M) != 0) attn_chunk_lc12_kernel<M><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); else launch_pdl(attn_chunk_kernel<M, true>, grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); } while (0)
    if (lane_cell) {
        strata::dispatch::served("attn.decode.chunk.lanecell");
        if (kv_mode == 3) STRATA_ATTN_LC(3);
        else if (kv_mode == 2) STRATA_ATTN_LC(2);
        else if (kv_mode == 1) STRATA_ATTN_LC(1);
        else STRATA_ATTN_LC(0);
    } else
#undef STRATA_ATTN_LC
#if defined(STRATA_HIP_GFX906)
    // Opt-in INT8 batched attention: prefill, verification and MTP (including n_q=1).
    // Other pool formats and lane-cell scoring keep their paths; qsa_decode_attn_step is unchanged.
    // A k8v4 model's MTP drafter uses INT8 pools and can therefore take this path.
    if (use_query_swizzle) {
        // use_query_swizzle already requires INT8, warp scoring, and the calling
        // thread's current device to be exactly gfx906 with a 64-lane wavefront.
        static const bool reduce12 = [] {
            const char* v = std::getenv("STRATA_GFX906_ATTN_REDUCE12");
            return v && v[0] == '1' && v[1] == '\0';
        }();
        if (reduce12) {
            launch_pdl(attn_chunk_kernel<1, false, true, true>, grid, dim3(THREADS), 0, st, q, pools, ids, steps,
                       (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            static const bool trace = [] {
                const char* v = std::getenv("STRATA_GFX906_ATTN_REDUCE12_TRACE");
                return v && v[0] == '1' && v[1] == '\0';
            }();
            static thread_local bool said = false;
            if (trace && !said) {
                said = true;
                std::fprintf(stderr, "strata attn-reduce12: selected=1 query_swizzle=1 kv_mode=1 nq=%lld cap=%lld\n",
                             (long long) n_q, (long long) cap);
            }
        } else {
            launch_pdl(attn_chunk_kernel<1, false, true>, grid, dim3(THREADS), 0, st, q, pools, ids, steps,
                       (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        }
    } else
#endif
#if !defined(__HIPCC__)
    if (kernel < 0 && kv_mode == 1 && attn_v3_on())   // (the parity harness names its kernel: never the environment)
        launch_pdl(attn_chunk_q8_v3_kernel, grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else
#endif
    if (kv_mode == 3)
        launch_pdl(STRATA_ATTN_CHUNK_SEL(3, pre), grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else if (kv_mode == 2)
        launch_pdl(STRATA_ATTN_CHUNK_SEL(2, pre), grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else if (kv_mode == 1)
        launch_pdl(STRATA_ATTN_CHUNK_SEL(1, pre), grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else
        launch_pdl(STRATA_ATTN_CHUNK_SEL(0, pre), grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
}

// qsa_decode_attn_batch's merge pass over the partials launch_chunks_batch wrote; `v2` names the merge kernel
void launch_merge_batch(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch, float* attn,
                        int64_t n_q, int v2, cudaStream_t st) {
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    const float* part_acc = scratch;
    const float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    const float* part_l = part_m + (size_t) n_chunks * s.n_head;
    launch_merge(v2, part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head, (unsigned) n_q, st);
}

}  // namespace

void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps ||
        !pools.page_table || n_q > 65535) {
        std::fprintf(stderr, "qsa_decode_attn_batch: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
    launch_chunks_batch(q, pools, ids, steps, cap, s, scratch, n_q, st, -1);
    launch_merge_batch(steps, cap, s, scratch, attn, n_q, attn_merge_v2(), st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

bool qsa_decode_attn_slots(const float* q, const QsaAttnSlotPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return true;
    if (n_q > kQsaAttnMaxSlots) return false;
    if (qsa_decode_attn_wmma_on()) return false;   // pancake: the per-query calls take the matrix-core chunk pass
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps) {
        std::fprintf(stderr, "qsa_decode_attn_slots: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    static const bool batch64 = [] {
        const char* v = std::getenv("STRATA_QSA_ATTN_BATCH64"); return v && v[0] == '1' && v[1] == '\0';
    }();
    // The compact descriptor does not carry upstream's optional FP8 flag.
    bool fp8 = false;
    for (int64_t z = 0; z < n_q; ++z) fp8 |= qsa_pools_fp8(pools.p[z]);
    const int group = batch64 && !fp8 ? 64 : kLegacyAttnSlots;
    if (n_q > group) {
        const size_t stride = (size_t) qsa_decode_attn_scratch_floats(cap, s);
        for (int64_t base = 0; base < n_q; base += group) {
            const int count = (int) std::min<int64_t>(group, n_q - base);
            QsaAttnSlotPools sub{};
            for (int i = 0; i < count; ++i) sub.p[i] = pools.p[base + i];
            if (!qsa_decode_attn_slots(q + (size_t)base * s.n_head * HD, sub, ids + (size_t)base * cap,
                    steps + (size_t)base * kStepCount, cap, s, scratch + (size_t)base * stride,
                    attn + (size_t)base * s.n_head * HD, count, stream)) {
                for (int i = 0; i < count; ++i) {
                    const size_t row = (size_t)base + i;
                    qsa_decode_attn_batch(q + row * s.n_head * HD, pools.p[row], ids + row * cap,
                        steps + row * kStepCount, cap, s, scratch + row * stride, attn + row * s.n_head * HD, 1, stream);
                }
            }
        }
        return true;
    }
    const int kv_mode = attn_kv_mode(pools.p[0]);
    for (int64_t z = 0; z < n_q; ++z) {
        if (!pools.p[z].page_table) {
            std::fprintf(stderr, "qsa_decode_attn_slots: missing page table\n");
            std::exit(1);
        }
        if (attn_kv_mode(pools.p[z]) != kv_mode) return false;
    }
    const bool lane_cell = lane_cell_attn();
#if defined(STRATA_ATTN_PRE75_BUILT)
    bool use_pre75 = false;
    if (!lane_cell && pre75_attn()) {
        if (!pre75_slots_on()) return false;
        use_pre75 = true;
    }
#endif
#if defined(STRATA_HIP_GFX906)
    static const bool query_swizzle = [] {
        const char* v = std::getenv("STRATA_GFX906_ATTN_QUERY_SWIZZLE"); return v && v[0] == '1';
    }();
    if (query_swizzle && !lane_cell && kv_mode == 1 && query_swizzle_gfx906_device()) return false;
#endif
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const bool use64 = batch64 && n_q > kLegacyAttnSlots;
    QsaAttnLegacySlots legacy{};
    QsaAttnSlotPtrs64 compact{};
    for (int64_t z = 0; z < n_q; ++z) {
        const auto& p = pools.p[z];
        if (!use64) { legacy.p[z] = p; continue; }
        auto& d = compact.p[z];
        d.k = kv_mode == 0 ? (const void*)p.k_pool : kv_mode == 2 ? (const void*)p.k_q4 : (const void*)p.k_q;
        d.v = kv_mode == 0 ? (const void*)p.v_pool : kv_mode == 1 ? (const void*)p.v_q : (const void*)p.v_q4;
        d.ks = p.k_scale; d.vs = p.v_scale; d.pages = p.page_table;
    }
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    cudaStream_t st = (cudaStream_t) stream;
#if defined(STRATA_ATTN_PRE75_BUILT)
    if (use_pre75) {
#if defined(__HIPCC__)
#define STRATA_ATTN_SLOTS_PRE75(M) do { if (use64) launch_pdl(attn_chunk_slots64_pre75_kernel<M, 8, true>, grid, dim3(THREADS), 0, st, q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); else launch_pdl(attn_chunk_slots_pre75_kernel<M, 8, true>, grid, dim3(THREADS), 0, st, q, legacy, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); } while (0)
#else
#define STRATA_ATTN_SLOTS_PRE75(M) do { if (use64) launch_pdl(attn_chunk_slots64_pre75_kernel<M, 2, false>, grid, dim3(THREADS), 0, st, q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); else launch_pdl(attn_chunk_slots_pre75_kernel<M, 2, false>, grid, dim3(THREADS), 0, st, q, legacy, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); } while (0)
#endif
        if (kv_mode == 3) STRATA_ATTN_SLOTS_PRE75(3);
        else if (kv_mode == 2) STRATA_ATTN_SLOTS_PRE75(2);
        else if (kv_mode == 1) STRATA_ATTN_SLOTS_PRE75(1);
        else STRATA_ATTN_SLOTS_PRE75(0);
#undef STRATA_ATTN_SLOTS_PRE75
    } else
#endif
    {
#define STRATA_ATTN_SLOTS(M, LC) do { if (use64) launch_pdl(attn_chunk_slots64_kernel<M, LC>, grid, dim3(THREADS), 0, st, q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); else if ((LC) && lane_cell_w12() && (M) != 0) attn_chunk_slots_lc12_kernel<M><<<grid, THREADS, 0, st>>>(q, legacy, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); else launch_pdl(attn_chunk_slots_kernel<M, LC>, grid, dim3(THREADS), 0, st, q, legacy, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); } while (0)
        if (lane_cell) {
            if (kv_mode == 3) STRATA_ATTN_SLOTS(3, true);
            else if (kv_mode == 2) STRATA_ATTN_SLOTS(2, true);
            else if (kv_mode == 1) STRATA_ATTN_SLOTS(1, true);
            else STRATA_ATTN_SLOTS(0, true);
        } else {
            if (kv_mode == 3) STRATA_ATTN_SLOTS(3, false);
            else if (kv_mode == 2) STRATA_ATTN_SLOTS(2, false);
            else if (kv_mode == 1) STRATA_ATTN_SLOTS(1, false);
            else STRATA_ATTN_SLOTS(0, false);
        }
#undef STRATA_ATTN_SLOTS
    }
    launch_merge(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
                 (unsigned) n_q, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_slots: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

void qsa_decode_attn_batch_rows(const float* q, const QsaAttnPoolsRows& rows, const int32_t* ids, const int32_t* steps,
                                int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    const QsaAttnPools& pools = rows.p[0];
    if (rows.n != n_q || n_q > kAttnRowsMax || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 ||
        !scratch || !ids || !steps) {
        std::fprintf(stderr, "qsa_decode_attn_batch_rows: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = attn_kv_mode(pools);
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    cudaStream_t st = (cudaStream_t) stream;
    // The plain kernel is what qsa_decode_attn_batch runs unless one of its variants is on (lane-cell scoring, the
    // pre-sm_75 / gfx103x kernel, the gfx906 swizzle): there each row goes through that call, one launch per row.
    static const bool lane_cell_rows = [] { const char* v = std::getenv("STRATA_ATTN_LANECELL"); return v && v[0] == '1'; }();
    bool per_row = lane_cell_rows;
    for (int64_t r = 0; !per_row && r < n_q; ++r) {
        if (!rows.p[r].page_table || attn_kv_mode(rows.p[r]) != kv_mode) per_row = true;
    }
#if defined(STRATA_ATTN_PRE75_BUILT)
    bool use_pre75 = false;
    if (!per_row && pre75_attn()) {
        if (pre75_slots_on()) use_pre75 = true;
        else per_row = true;
    }
#endif
#if defined(STRATA_HIP_GFX906)
    per_row = true;
#if defined(STRATA_ATTN_PRE75_BUILT)
    use_pre75 = false;
#endif
#endif
    per_row = per_row || qsa_decode_attn_wmma_on();   // pancake: each row through the matrix-core chunk pass
    if (per_row) {
        for (int64_t r = 0; r < n_q; ++r)
            qsa_decode_attn_batch(q + (size_t) r * s.n_head * HD, rows.p[r], ids + (size_t) r * cap,
                                  steps + (size_t) r * kStepCount, cap, s, scratch + (size_t) r * stride,
                                  attn + (size_t) r * s.n_head * HD, 1, stream);
        return;
    }
#if defined(STRATA_ATTN_PRE75_BUILT)
    if (use_pre75) {
#if defined(__HIPCC__)
#define STRATA_ATTN_ROWS_PRE75(M) launch_pdl(attn_chunk_rows_pre75_kernel<M, 8, true>, grid, dim3(THREADS), 0, st, q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
#else
#define STRATA_ATTN_ROWS_PRE75(M) launch_pdl(attn_chunk_rows_pre75_kernel<M, 2, false>, grid, dim3(THREADS), 0, st, q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
#endif
        if (kv_mode == 3) STRATA_ATTN_ROWS_PRE75(3);
        else if (kv_mode == 2) STRATA_ATTN_ROWS_PRE75(2);
        else if (kv_mode == 1) STRATA_ATTN_ROWS_PRE75(1);
        else STRATA_ATTN_ROWS_PRE75(0);
#undef STRATA_ATTN_ROWS_PRE75
    } else
#endif
    {
#define STRATA_ATTN_ROWS(M) launch_pdl(attn_chunk_rows_kernel<M>, grid, dim3(THREADS), 0, st, q, rows, ids, steps, (int) s.n_head_kv, \
        (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
        if (kv_mode == 3) STRATA_ATTN_ROWS(3);
        else if (kv_mode == 2) STRATA_ATTN_ROWS(2);
        else if (kv_mode == 1) STRATA_ATTN_ROWS(1);
        else STRATA_ATTN_ROWS(0);
#undef STRATA_ATTN_ROWS
    }
    launch_merge(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
                 (unsigned) n_q, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch_rows: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s) {
    const int64_t chunks = (cap + CHUNK - 1) / CHUNK;
    return (uint64_t) chunks * (uint64_t) s.n_head * (HD + 2) + 64;
}

void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                          int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream) {
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !step ||
        !pools.page_table) {
        std::fprintf(stderr, "qsa_decode_attn: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = pools.k_q4 != nullptr ? 2 : (pools.k_q != nullptr && pools.v_q4 != nullptr ? 3
                        : (pools.k_q != nullptr ? 1 : 0));
    if (kv_mode == 3 ? (!pools.k_scale || !pools.v_q4)
                     : (kv_mode == 2 ? (!pools.v_q4) : (kv_mode == 1 ? (!pools.v_q || !pools.k_scale || !pools.v_scale)
                                                                     : (!pools.k_pool || !pools.v_pool)))) {
        std::fprintf(stderr, "qsa_decode_attn: incomplete KV pools\n");
        std::exit(1);
    }
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv);
    cudaStream_t st = (cudaStream_t) stream;
    // pancake: STRATA_ATTN_WMMA=1 - the chunk pass on gfx11 matrix cores; the merge below is the same
    const bool wmma_done = qsa_decode_attn_wmma_on() && qsa_decode_attn_wmma_chunks(q, pools, ids, step, cap, s, scratch, 1, st);
    // LEADS.md Part O O9: STRATA_QSA_SPLIT_GRID=N for the single query too (bitwise; not where PR #540's or the Turing v3 kernel runs)
    int split_blocks1 = qsa_split_blocks(qsa_split_grid_target(), s.n_head_kv, 1, n_chunks);
#if defined(STRATA_ATTN_PRE75_BUILT)
    if (pre75_attn()) split_blocks1 = 0;
#endif
#if !defined(__HIPCC__)
    if (kv_mode == 1 && attn_v3_on()) split_blocks1 = 0;
#endif
    if (wmma_done) {
    } else if (split_blocks1 > 0)
        launch_chunk_split(kv_mode, split_blocks1, 1, n_chunks, q, pools, ids, step, s, scale, part_acc, part_m, part_l, 0, 0, false, st);
    else
#if !defined(__HIPCC__)
    if (kv_mode == 1 && attn_v3_on())
        launch_pdl(attn_chunk_q8_v3_kernel, grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else
#endif
    if (kv_mode == 3)
        launch_pdl(STRATA_ATTN_CHUNK(3), grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else if (kv_mode == 2)
        launch_pdl(STRATA_ATTN_CHUNK(2), grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else if (kv_mode == 1)
        launch_pdl(STRATA_ATTN_CHUNK(1), grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else
        launch_pdl(STRATA_ATTN_CHUNK(0), grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    launch_merge(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, step, attn, 0, (unsigned) s.n_head, 1u, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

// qsa_merge_daily_parity: qsa_decode_attn_batch's two passes apart, the chunk kernel and the merge named by the
// arguments (never the environment), so the Daily's kernels and upstream's can be run on the same inputs and the
// outputs compared bit for bit.  The engine never calls these.
void qsa_decode_attn_chunks_only(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                 int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, int daily_chunk,
                                 void* stream) {
    if (n_q <= 0 || n_q > 65535 || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch ||
        !q || !ids || !steps || !pools.page_table || (daily_chunk != 0 && daily_chunk != 1 && daily_chunk != 2 && daily_chunk != 3 && daily_chunk != 4 && daily_chunk != 5 && daily_chunk != 6)) {   // 4: STRATA_QSA_SPLIT_GRID, 6: STRATA_VERIFY_SHARED_SCAN (the parity harness)
        std::fprintf(stderr, "qsa_decode_attn_chunks_only: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    launch_chunks_batch(q, pools, ids, steps, cap, s, scratch, n_q, (cudaStream_t) stream, daily_chunk);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_chunks_only: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void qsa_decode_attn_merge_only(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch,
                                float* attn, int64_t n_q, int v2, void* stream) {
    if (n_q <= 0 || n_q > 65535 || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch ||
        (v2 != 0 && v2 != 1) || !steps || !attn) {
        std::fprintf(stderr, "qsa_decode_attn_merge_only: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    launch_merge_batch(steps, cap, s, scratch, attn, n_q, v2, (cudaStream_t) stream);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_merge_only: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
namespace {

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) attn_prompt_rx6700_exact_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ attn, int cap) {
    const int qi = (int) blockIdx.x, kvh = (int) blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    q += (size_t) qi * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) qi * (size_t) cap;
    step += (size_t) qi * kStepCount;
    attn += (size_t) qi * (size_t) (n_kv_heads * G) * HD;

    const int raw_ids = __ldg(step + kStepWidth);
    const int n_chunks = (cap + CHUNK - 1) / CHUNK;
    const int n_act = raw_ids > 0 ? min(n_chunks, (raw_ids + CHUNK - 1) / CHUNK) : 0;
    const int n_ids = min(raw_ids, n_act * CHUNK);
    if (n_act <= 0) {
#pragma unroll
        for (int h = 0; h < G; ++h) attn[(size_t) (kvh * G + h) * HD + t] = 0.0f;
        return;
    }

    constexpr int kCacheChunks = (G <= 8) ? 8 : 1;
    __shared__ __align__(16) float sq[G][HD];
    __shared__ __align__(16) float spt[CHUNK][G];
    __shared__ float sp_buf[kCacheChunks][G][CHUNK];
    __shared__ long long srow_buf[kCacheChunks][CHUNK];
    __shared__ float sm_buf[kCacheChunks][G];
    __shared__ float sM[G];
    __shared__ float sm_c[G];
    __shared__ float sl_c[G];

    for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    if (t < G) sM[t] = -FLT_MAX;
    __syncthreads();

    constexpr int NC = 8;
    const int hd = head_of_lane(lane);
    const bool cached_scores = (n_act <= kCacheChunks);

    auto load_chunk_rows_and_scores = [&](int slot, int c0, int n_here) {
        long long* srow = srow_buf[slot];
        float (*sp)[CHUNK] = sp_buf[slot];
        if (t < CHUNK) {
            long long r = -1;
            if (t < n_here) {
                const int cell = ids[c0 + t];
                const long long page = (long long) p.page_table[cell / page_size];
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            srow[t] = r;
        }
        __syncthreads();
        for (int i = 0; i < CHUNK / WARPS; i += NC) {
            int cc[NC];
            bool all_ok = true;
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                cc[j] = warp + WARPS * (i + j);
                all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
            }
            if (all_ok) {
                float kk[NC][8];
#pragma unroll
                for (int j = 0; j < NC; ++j) load8<KV_MODE>(p, false, srow[cc[j]], lane * 8, kk[j]);
                float pp[NC][16];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
#pragma unroll
                    for (int j = 0; j < NC; ++j)
                        pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                                   kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
                }
#pragma unroll
                for (int j = 0; j < NC; ++j) {
#pragma unroll
                    for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                    const float sj = reduce12<true>(pp[j], lane);
                    if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj * scale;
                }
            } else {
                for (int k = 0; k < NC; ++k) {
                    const int c = cc[k];
                    if (c >= n_here || srow[c] < 0) {
                        if (lane < G) sp[lane][c] = -FLT_MAX;
                        continue;
                    }
                    float k8[8];
                    load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
                    float part[16];
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                        part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                  k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    }
#pragma unroll
                    for (int h = G; h < 16; ++h) part[h] = 0.0f;
                    const float s = reduce12<true>(part, lane);
                    if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
                }
            }
        }
        __syncthreads();
    };

    if (cached_scores) {
        for (int ci = 0; ci < n_act; ++ci) {
            const int c0 = ci * CHUNK;
            const int n_here = min(CHUNK, n_ids - c0);
            load_chunk_rows_and_scores(ci, c0, n_here);
            for (int h = warp; h < G; h += WARPS) {
                const float a = sp_buf[ci][h][lane], b = sp_buf[ci][h][lane + 32];
                const float m = warp_max_x<true>(fmaxf(a, b));
                if (lane == 0) {
                    sm_buf[ci][h] = m;
                    sM[h] = fmaxf(sM[h], m);
                }
            }
            __syncthreads();
        }
    } else {
        for (int c0 = 0; c0 < n_ids; c0 += CHUNK) {
            const int n_here = min(CHUNK, n_ids - c0);
            load_chunk_rows_and_scores(0, c0, n_here);
            for (int h = warp; h < G; h += WARPS) {
                const float a = sp_buf[0][h][lane], b = sp_buf[0][h][lane + 32];
                const float m = warp_max_x<true>(fmaxf(a, b));
                if (lane == 0) sM[h] = fmaxf(sM[h], m);
            }
            __syncthreads();
        }
    }

    float L[G], out_acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) { L[h] = 0.0f; out_acc[h] = 0.0f; }

    for (int ci = 0; ci < n_act; ++ci) {
        const int c0 = ci * CHUNK;
        const int n_here = min(CHUNK, n_ids - c0);
        const int slot = cached_scores ? ci : 0;
        if (!cached_scores) load_chunk_rows_and_scores(0, c0, n_here);
        const long long* srow = srow_buf[slot];
        const float (*sp)[CHUNK] = sp_buf[slot];
        for (int h = warp; h < G; h += WARPS) {
            const float a = sp[h][lane], b = sp[h][lane + 32];
            const float m = cached_scores ? sm_buf[ci][h] : warp_max_x<true>(fmaxf(a, b));
            const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
            const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
            spt[lane][h] = ea;
            spt[lane + 32][h] = eb;
            const float l = warp_sum_x<true>(ea + eb);
            if (lane == 0) {
                sm_c[h] = m;
                sl_c[h] = l;
            }
        }
        __syncthreads();

        float chunk_acc[G];
#pragma unroll
        for (int h = 0; h < G; ++h) chunk_acc[h] = 0.0f;
        int c = 0;
        for (; c + 4 <= n_here; c += 4) {
            const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
            if ((r0 | r1 | r2 | r3) < 0) break;
            const float v0 = load_v1<KV_MODE>(p, r0, t), v1 = load_v1<KV_MODE>(p, r1, t);
            const float v2 = load_v1<KV_MODE>(p, r2, t), v3 = load_v1<KV_MODE>(p, r3, t);
            fold_cell<G>(chunk_acc, spt[c], v0);
            fold_cell<G>(chunk_acc, spt[c + 1], v1);
            fold_cell<G>(chunk_acc, spt[c + 2], v2);
            fold_cell<G>(chunk_acc, spt[c + 3], v3);
        }
        for (; c < n_here; ++c) {
            if (srow[c] < 0) continue;
            fold_cell<G>(chunk_acc, spt[c], load_v1<KV_MODE>(p, srow[c], t));
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float mc = sm_c[h];
            if (mc != -FLT_MAX) {
                const float w = __expf(mc - sM[h]);
                L[h] = fmaf(sl_c[h], w, L[h]);
                out_acc[h] = fmaf(chunk_acc[h], w, out_acc[h]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int h = 0; h < G; ++h) attn[(size_t) (kvh * G + h) * HD + t] = L[h] > 0.0f ? (out_acc[h] / L[h]) : 0.0f;
}

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) attn_prompt_rx6700_fast_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ attn, int cap) {
    const int qi = (int) blockIdx.x, kvh = (int) blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    q += (size_t) qi * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) qi * (size_t) cap;
    step += (size_t) qi * kStepCount;
    attn += (size_t) qi * (size_t) (n_kv_heads * G) * HD;

    const int raw_ids = __ldg(step + kStepWidth);
    const int n_chunks = (cap + CHUNK - 1) / CHUNK;
    const int n_act = raw_ids > 0 ? min(n_chunks, (raw_ids + CHUNK - 1) / CHUNK) : 0;
    const int n_ids = min(raw_ids, n_act * CHUNK);
    if (n_act <= 0) {
#pragma unroll
        for (int h = 0; h < G; ++h) attn[(size_t) (kvh * G + h) * HD + t] = 0.0f;
        return;
    }

    __shared__ __align__(16) float sq[G][HD];
    __shared__ int2 sq_i8[G][32];
    __shared__ float sq_sc[G][4];
    __shared__ float sp[G][CHUNK];
    __shared__ __align__(16) float spt[CHUNK][G];
    __shared__ long long srow[CHUNK];
    __shared__ float sm_c[G];
    __shared__ float sl_c[G];

    if constexpr (KV_MODE == 1) {
        auto pack4 = [](float a, float b, float c, float d, float inv) -> int {
            const uint32_t b0 = (uint8_t) (int8_t) __float2int_rn(a * inv);
            const uint32_t b1 = (uint8_t) (int8_t) __float2int_rn(b * inv);
            const uint32_t b2 = (uint8_t) (int8_t) __float2int_rn(c * inv);
            const uint32_t b3 = (uint8_t) (int8_t) __float2int_rn(d * inv);
            return (int) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        };
        for (int h = warp; h < G; h += WARPS) {
            const float* qh = q + (size_t) (kvh * G + h) * HD + lane * 8;
            const float4 qa = *reinterpret_cast<const float4*>(qh);
            const float4 qb = *reinterpret_cast<const float4*>(qh + 4);
            float mx = fmaxf(fmaxf(fmaxf(fabsf(qa.x), fabsf(qa.y)), fmaxf(fabsf(qa.z), fabsf(qa.w))),
                             fmaxf(fmaxf(fabsf(qb.x), fabsf(qb.y)), fmaxf(fabsf(qb.z), fabsf(qb.w))));
            mx = fmaxf(mx, shfl_x<true, 4>(mx));
            mx = fmaxf(mx, shfl_x<true, 2>(mx));
            mx = fmaxf(mx, shfl_x<true, 1>(mx));
            const float qsc = mx > 0.0f ? (mx / 127.0f) : 0.0f;
            const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
            sq_i8[h][lane] = make_int2(pack4(qa.x, qa.y, qa.z, qa.w, inv), pack4(qb.x, qb.y, qb.z, qb.w, inv));
            if ((lane & 7) == 0) sq_sc[h][lane >> 3] = qsc;
        }
    } else {
        for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    }
    __syncthreads();

    float M[G], L[G], out_acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) { M[h] = -FLT_MAX; L[h] = 0.0f; out_acc[h] = 0.0f; }

    constexpr int NC = 8;
    const int hd = head_of_lane(lane);

    for (int c0 = 0; c0 < n_ids; c0 += CHUNK) {
        const int n_here = min(CHUNK, n_ids - c0);
        if (t < CHUNK) {
            long long r = -1;
            if (t < n_here) {
                const int cell = ids[c0 + t];
                const long long page = (long long) p.page_table[cell / page_size];
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            srow[t] = r;
        }
        __syncthreads();

        for (int i = 0; i < CHUNK / WARPS; i += NC) {
            int cc[NC];
            bool all_ok = true;
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                cc[j] = warp + WARPS * (i + j);
                all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
            }
            if (all_ok) {
                float pp[NC][16];
                if constexpr (KV_MODE == 1) {
                    int2 kq[NC];
                    float ksc[NC];
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        const long long row = srow[cc[j]];
                        kq[j] = *reinterpret_cast<const int2*>(p.k_q + row * HD + lane * 8);
                        ksc[j] = __half2float(__ushort_as_half(p.k_scale[row * (HD / KV_Q8_GROUP) + (lane >> 3)]));
                    }
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const int2 qq = sq_i8[h][lane];
                        const float qsc = sq_sc[h][lane >> 3];
#pragma unroll
                        for (int j = 0; j < NC; ++j) {
                            int idot = STRATA_DP4A(kq[j].x, qq.x, 0);
                            idot = STRATA_DP4A(kq[j].y, qq.y, idot);
                            pp[j][h] = (float) idot * (ksc[j] * qsc);
                        }
                    }
                } else {
                    float kk[NC][8];
#pragma unroll
                    for (int j = 0; j < NC; ++j) load8<KV_MODE>(p, false, srow[cc[j]], lane * 8, kk[j]);
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
#pragma unroll
                        for (int j = 0; j < NC; ++j)
                            pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                                       kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
                    }
                }
#pragma unroll
                for (int j = 0; j < NC; ++j) {
#pragma unroll
                    for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                    const float sj = reduce12<true>(pp[j], lane);
                    if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj * scale;
                }
            } else {
                for (int k = 0; k < NC; ++k) {
                    const int c = cc[k];
                    if (c >= n_here || srow[c] < 0) {
                        if (lane < G) sp[lane][c] = -FLT_MAX;
                        continue;
                    }
                    float part[16];
                    if constexpr (KV_MODE == 1) {
                        const long long row = srow[c];
                        const int2 kq = *reinterpret_cast<const int2*>(p.k_q + row * HD + lane * 8);
                        const float ksc = __half2float(__ushort_as_half(p.k_scale[row * (HD / KV_Q8_GROUP) + (lane >> 3)]));
#pragma unroll
                        for (int h = 0; h < G; ++h) {
                            const int2 qq = sq_i8[h][lane];
                            int idot = STRATA_DP4A(kq.x, qq.x, 0);
                            idot = STRATA_DP4A(kq.y, qq.y, idot);
                            part[h] = (float) idot * (ksc * sq_sc[h][lane >> 3]);
                        }
                    } else {
                        float k8[8];
                        load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
#pragma unroll
                        for (int h = 0; h < G; ++h) {
                            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                            part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                        }
                    }
#pragma unroll
                    for (int h = G; h < 16; ++h) part[h] = 0.0f;
                    const float s = reduce12<true>(part, lane);
                    if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
                }
            }
        }
        __syncthreads();

        for (int h = warp; h < G; h += WARPS) {
            const float a = sp[h][lane], b = sp[h][lane + 32];
            const float m = warp_max_x<true>(fmaxf(a, b));
            const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
            const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
            spt[lane][h] = ea;
            spt[lane + 32][h] = eb;
            const float l = warp_sum_x<true>(ea + eb);
            if (lane == 0) { sm_c[h] = m; sl_c[h] = l; }
        }
        __syncthreads();

        float chunk_acc[G];
#pragma unroll
        for (int h = 0; h < G; ++h) chunk_acc[h] = 0.0f;
        int c = 0;
        for (; c + 4 <= n_here; c += 4) {
            const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
            if ((r0 | r1 | r2 | r3) < 0) break;
            const float v0 = load_v1<KV_MODE>(p, r0, t), v1 = load_v1<KV_MODE>(p, r1, t);
            const float v2 = load_v1<KV_MODE>(p, r2, t), v3 = load_v1<KV_MODE>(p, r3, t);
            fold_cell<G>(chunk_acc, spt[c], v0);
            fold_cell<G>(chunk_acc, spt[c + 1], v1);
            fold_cell<G>(chunk_acc, spt[c + 2], v2);
            fold_cell<G>(chunk_acc, spt[c + 3], v3);
        }
        for (; c < n_here; ++c) {
            if (srow[c] < 0) continue;
            fold_cell<G>(chunk_acc, spt[c], load_v1<KV_MODE>(p, srow[c], t));
        }

#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float mc = sm_c[h];
            if (mc != -FLT_MAX) {
                const float Mold = M[h];
                const float Mnew = fmaxf(Mold, mc);
                const float alpha = (Mold == -FLT_MAX) ? 0.0f : __expf(Mold - Mnew);
                const float beta = __expf(mc - Mnew);
                M[h] = Mnew;
                L[h] = fmaf(sl_c[h], beta, L[h] * alpha);
                out_acc[h] = fmaf(chunk_acc[h], beta, out_acc[h] * alpha);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int h = 0; h < G; ++h) attn[(size_t) (kvh * G + h) * HD + t] = L[h] > 0.0f ? (out_acc[h] / L[h]) : 0.0f;
}

}  // namespace
#endif

bool qsa_prompt_attn_rx6700_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                  int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (n_q < 16 || !strata::core::rdna23_rx6700xt() || qsa_pools_fp8(pools) ||
        pools.k_q4 != nullptr || pools.v_q4 != nullptr || s.head_dim != HD ||
        s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !q || !ids || !steps || !pools.page_table || !attn)
        return false;
    const int kv_mode = pools.k_q != nullptr ? 1 : 0;
    if (kv_mode == 1 && (!pools.v_q || !pools.k_scale || !pools.v_scale)) return false;
    if (kv_mode == 0 && (!pools.k_pool || !pools.v_pool)) return false;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_q, (unsigned) s.n_head_kv);
    cudaStream_t st = (cudaStream_t) stream;
    if (strata::core::rdna23_exact()) {
        if (kv_mode == 1)
            attn_prompt_rx6700_exact_kernel<1><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                           (int) s.page_size, scale, attn, (int) cap);
        else
            attn_prompt_rx6700_exact_kernel<0><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                           (int) s.page_size, scale, attn, (int) cap);
    } else {
        if (kv_mode == 1)
            attn_prompt_rx6700_fast_kernel<1><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                          (int) s.page_size, scale, attn, (int) cap);
        else
            attn_prompt_rx6700_fast_kernel<0><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                          (int) s.page_size, scale, attn, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_rx6700_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
#else
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) attn; (void) n_q; (void) stream;
    return false;
#endif
}

}  // namespace strata::kernels
