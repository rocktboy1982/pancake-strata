// src/kernels/cuda/attn_pf_gfx1100.cuh - a prompt's attention on gfx1100 with int8 KV: qsa_prompt_attn_batch_gated in a third of the time, for
// STRATA_PA_FAST=1 (q and p as one FP16 number each).  Included by qsa_prompt_attn.cu.
//
// Every query has up to 2,051 cells of its own, so there is no matrix of queries by cells to multiply.  But gfx11's 16 x 16 x 16 matrix instruction takes
// the even rows of its first factor from lanes 0 to 15 and the odd ones from lanes 16 to 31, and a row meets only the columns of its own sixteen lanes.
// So one instruction multiplies one query's eight heads with sixteen cells of that query, and another query's eight with sixteen of its own.
//
// A group is two waves for two neighbouring queries and one KV head.  Each wave has half of the 256 dimensions, of the keys and of the values, and lanes
// 0 to 15 are for the first query, 16 to 31 for the second.  Sixteen cells at a time:
//   1. each wave works out its half of x = q . k, and the two exchange the halves in shared memory;
//   2. p = 2^(x - top + 2), top being the head's largest x so far; when that grows by much, the sums so far are scaled down;
//   3. each wave adds up p v for its half of the values.
// While it works on one half's codes the other half's are on their way, and the next cells' addresses.
//
// A code c is used as the FP16 number whose bits are the byte c + 128.  That is (c + 128) / 2^24, exactly, and the matrix instruction keeps such denormal
// numbers, so nothing is converted; the 128 comes off again with the sums of q and of p.
//
// A query's result does not depend on which query it is paired with.
#if defined(__HIPCC__)
namespace pairs1100 {
constexpr int HEADS = 8, DIM = 256;                          // the query heads of a KV head; a head's dimensions
constexpr int LIST = (129 + 3) * 16, LIST_BYTES = LIST * 4;  // a query's cells: 129 batches of sixteen, and the three more that a wave asks for ahead
constexpr uint32_t GONE = 16;                                // in a cell's place in the list: its page is not resident, so its p and scales are 0.  Places are multiples of
                                                             // 256; a load 16 bytes into the first page is still aligned and inside the pool, and its result is not used
struct Layout { int64_t width, rows, total; };               // the parts of the scratch memory, in bytes
inline Layout layout(int64_t nq) {
    Layout l{};
    auto take = [&](int64_t& at, int64_t n) { at = l.total; l.total += (n + 255) / 256 * 256; };
    take(l.width, nq * 4);
    take(l.rows, nq * LIST_BYTES);
    return l;
}
struct Args {
    const float* q; const int8_t *k, *v; const uint16_t *ks, *vs; const float* qf; uint16_t* o16; int64_t ld16; uint8_t* scratch; Layout l; int nq; float scale;
};
#if defined(__gfx1100__)
typedef const __attribute__((address_space(1))) uint8_t* Dev;     // device memory: a flat load would count as a local one too, and a barrier would wait for it
typedef float F4 __attribute__((ext_vector_type(4)));
typedef uint32_t U2 __attribute__((ext_vector_type(2)));
typedef _Float16 H2 __attribute__((ext_vector_type(2)));
typedef _Float16 H16 __attribute__((ext_vector_type(16)));
typedef float F8 __attribute__((ext_vector_type(8)));
typedef uint32_t W4 __attribute__((ext_vector_type(4)));
typedef uint32_t W8 __attribute__((ext_vector_type(8)));
template <class T> using Con = const __attribute__((address_space(4))) T*;             // read by the scalar unit
template <class T> __device__ __forceinline__ Dev dev(const T* p) { return (Dev) p; }
template <class V> __device__ __forceinline__ V at(Dev p, uint32_t byte) { return *(const __attribute__((address_space(1))) V*) (p + byte); }     // a uniform base, a lane's 32-bit offset
__device__ __forceinline__ void keep() { asm volatile("" ::: "memory"); }             // no memory access moves across
__device__ __forceinline__ void order() { __builtin_amdgcn_sched_barrier(0); }        // no instruction moves across
__device__ __forceinline__ uint32_t of_first(uint32_t v) { return (uint32_t) __builtin_amdgcn_readfirstlane((int) v); }
__device__ __forceinline__ void lds_barrier() {              // a work-group barrier that orders shared memory only: it does not wait for loads from device memory
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
template <int O> __device__ __forceinline__ float of_other(float v) { return s26ts::xmov<O>(v); }       // lane ^ O's
template <int L> __device__ __forceinline__ float of_16th(float v) {                  // lane L of each sixteen's
    constexpr uint32_t s = 0x11111111u * (uint32_t) L;
    return __uint_as_float(__builtin_amdgcn_permlane16(__float_as_uint(v), __float_as_uint(v), s, s, false, false));
}
__device__ __forceinline__ void of_heads(float v, float* o) {                         // a sixteen's lanes 2 h are its eight heads': all of them to every lane
    o[0] = of_16th<0>(v); o[1] = of_16th<2>(v); o[2] = of_16th<4>(v); o[3] = of_16th<6>(v);
    o[4] = of_16th<8>(v); o[5] = of_16th<10>(v); o[6] = of_16th<12>(v); o[7] = of_16th<14>(v);
}
__device__ __forceinline__ F8 multiply(H16 a, H16 b, F8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }
__device__ __forceinline__ H16 as_fp16(W4 t) {                                        // sixteen bytes, each as an FP16 number's bits
    const uint32_t lo = 0x0c010c00u, hi = 0x0c030c02u;
    return __builtin_bit_cast(H16, W8{__builtin_amdgcn_perm(0, t.x, lo), __builtin_amdgcn_perm(0, t.x, hi), __builtin_amdgcn_perm(0, t.y, lo), __builtin_amdgcn_perm(0, t.y, hi),
                                      __builtin_amdgcn_perm(0, t.z, lo), __builtin_amdgcn_perm(0, t.z, hi), __builtin_amdgcn_perm(0, t.w, lo), __builtin_amdgcn_perm(0, t.w, hi)});
}
#endif
}  // namespace pairs1100

// Where each query's cells lie: the bytes from the first code of their keys (or values) under KV head 0.  Sixteen cells in the order 0 8 1 9 .. 7 15, so that
// a lane has its two side by side.
__global__ void __launch_bounds__(256) pairs_rows_gfx1100_kernel(const int32_t* ids, const int32_t* steps, const int32_t* table, int cap, pairs1100::Args a) {
    using namespace pairs1100;
    const int q = blockIdx.x, w = steps[(size_t) q * kStepCount + kStepWidth];
    if (threadIdx.x == 0) reinterpret_cast<int32_t*>(a.scratch + a.l.width)[q] = w;
    uint32_t* const rows = reinterpret_cast<uint32_t*>(a.scratch + a.l.rows) + (size_t) q * LIST;
    for (int i = threadIdx.x; i < LIST; i += 256) {
        const int c = (i & ~15) + ((i & 15) >> 1) + (i & 1) * 8;
        int page = 0, cell = 0;                              // past the end: some cell, whose p and scales will be 0
        if (c < w) { cell = ids[(size_t) q * cap + c]; page = table[cell >> 2]; }
        rows[i] = page < 0 ? GONE : (uint32_t) (page * 8 + (cell & 3)) * DIM;
    }
}

__global__ void __launch_bounds__(64) pairs_attn_gfx1100_kernel(pairs1100::Args a) {
#if defined(__gfx1100__)
    using namespace pairs1100;
    // a wave's codes of 64 dimensions and both queries' cells: the keys' [16 dimensions][query][cell][dimension], the values' [16 dimensions][query][dimension][cell]
    __shared__ __align__(16) uint8_t codes[2][2112];
    __shared__ __align__(16) uint8_t halves[2][2][HEADS][64];    // [wave][query][head][cell]: the waves' halves of x
    __shared__ __align__(16) uint8_t scales[2][2][2][32];        // [wave][64 dimensions][query][cell]: the values' scales, FP16
    const uint32_t lane = threadIdx.x & 31, wave = of_first(threadIdx.x >> 5), side = lane >> 4, j = lane & 15, head = j >> 1, kvh = blockIdx.y;
    const uint32_t first = blockIdx.x * 2, both = (int) first + 1 < a.nq ? 1u : 0u, me = side & both;     // the last query of an odd number is its own partner
    const Con<int32_t> width = (Con<int32_t>) (a.scratch + a.l.width) + first;
    const int w0 = width[0], w1 = width[both], w = side ? w1 : w0, batches = (max(w0, w1) + 15) >> 4, full = min(w0, w1) >> 4;

    // the heads' q in FP16, sixteen dimensions a vector and two lanes a head; and what takes the 128s off x
    H16 q[8]; float less[2][8];
    {
        const Dev p = dev(a.q) + ((size_t) first * 16 + kvh * HEADS) * DIM * 4 + wave * (DIM / 2 * 4);
        const uint32_t off = me * 16 * DIM * 4 + head * DIM * 4;
        float s[2] = {0, 0};
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            F4 v[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) v[i] = at<F4>(p, off + (g * 16 + i) * 16);
            keep();
#pragma unroll
            for (int i = 0; i < 64; ++i) {
                const _Float16 h = (_Float16) v[i >> 2][i & 3];
                q[g * 4 + (i >> 4)][i & 15] = h; s[g] += (float) h;
            }
            order();
        }
#pragma unroll
        for (int g = 0; g < 2; ++g) of_heads(s[g] * (-128.0f / 16777216.0f), less[g]);
    }

    const Dev list = dev(a.scratch + a.l.rows) + (size_t) first * LIST_BYTES;
    const Dev k = dev(a.k) + kvh * 4 * DIM + wave * 128, v = dev(a.v) + kvh * 4 * DIM + wave * 128;
    const Dev ks = dev(a.ks) + kvh * 32 + wave * 4, vs = dev(a.vs) + kvh * 32 + wave * 4;
    // a lane loads sixteen dimensions (`part` of the 64) of cells r and r + 8 of a query's sixteen, and of the half `side` of them: r = 0 .. 3 and 4 .. 7
    const uint32_t part = (lane >> 2) & 3, r = lane & 3, z = side * 4 + r, part16 = part * 16;
    U2 na, nb; uint32_t own; H2 kc, vc;                      // two cells of either query, and lane j's cell, of the batch after this one; the scales
    auto want = [&](int b) {
        const Dev l = list + b * 64;
        na = at<U2>(l, z * 8); nb = at<U2>(l + both * LIST_BYTES, z * 8); own = at<uint32_t>(l, me * LIST_BYTES + ((j & 7) * 2 + (j >> 3)) * 4);
        keep();
    };
    W4 f0[4], f1[4];                                         // codes on their way, 64 dimensions each
    auto fetch = [&](W4* f, Dev p, U2 ra, U2 rb) {
        f[0] = at<W4>(p, ra.x); f[1] = at<W4>(p, ra.y); f[2] = at<W4>(p, rb.x); f[3] = at<W4>(p, rb.y);
        keep();
    };
    uint8_t* const mem = codes[wave];
    auto put_keys = [&](W4* f) {
#pragma unroll
        for (int i = 0; i < 4; ++i) *(W4*) (mem + part * 512 + z * 16 + i * 128) = f[i] ^ 0x80808080u;
        keep();
    };
    const uint32_t sel1 = r & 1 ? 0x03070105u : 0x06020400u, sel2 = r & 2 ? 0x03020706u : 0x05040100u;
    auto turned = [&](uint32_t t) {                          // four lanes' four bytes: cells by dimensions to dimensions by cells
        t = __builtin_amdgcn_perm(__float_as_uint(of_other<1>(__uint_as_float(t))), t, sel1);
        return __builtin_amdgcn_perm(__float_as_uint(of_other<2>(__uint_as_float(t))), t, sel2);
    };
    // (parts 2 and 3 lie 64 bytes on, and an odd part's cells 8 to 15 before its 0 to 7: so a store's 32 words go to 32 banks)
    const uint32_t base = part * 512 + (part >> 1) * 64 + r * 16 + side * 4, cells0 = base + (part & 1) * 8, cells8 = base + ((part & 1) ^ 1) * 8;
    auto put_values = [&](W4* f) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int m = 0; m < 4; ++m) *(uint32_t*) (mem + (i & 1 ? cells8 : cells0) + (i >> 1) * 256 + m * 64) = turned(f[i][m]) ^ 0x80808080u;
        keep();
    };
    const bool reads = (j & 1) == side;                      // of a head's two lanes, the one the matrix instruction takes p from: it has cells 0 to 7
    const uint32_t eight = side * 512 + head * 64 + (reads ? 0 : 32);

    F8 acc[8]; float ones[2] = {0, 0}, sum = 0.0f, top = -1e30f;         // the sums of p v, of p times the values' scales, of p; the largest x (none yet)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = F8{0, 0, 0, 0, 0, 0, 0, 0};
    want(0);
    U2 ra = na + part16, rb = nb + part16;
    kc = at<H2>(ks, own >> 5); vc = at<H2>(vs, own >> 5);
    bool gone = (own & GONE) != 0;                           // lane j's cell of this batch is not resident
    fetch(f0, k, ra, rb); fetch(f1, k + 64, ra, rb);
    want(1);
    for (int b = 0; b < batches; ++b) {
        float x[8] = {0, 0, 0, 0, 0, 0, 0, 0};               // the wave's half of x: of the eight heads and cell j
        auto keys = [&](int g) {
            F8 y = F8{less[g][0], less[g][1], less[g][2], less[g][3], less[g][4], less[g][5], less[g][6], less[g][7]};
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const W4 t = *(const W4*) (mem + c * 512 + lane * 16);
                y = multiply(q[g * 4 + c], as_fp16(t), y);
            }
            const float f = (float) kc[g] * a.scale;
#pragma unroll
            for (int h = 0; h < 8; ++h) x[h] = fmaf(y[h], f, x[h]);
        };
        put_keys(f0); fetch(f0, v, ra, rb); keys(0);
        put_keys(f1); fetch(f1, v + 64, ra, rb); keys(1);
        if (b >= full || __builtin_amdgcn_ballot_w32(gone) != 0) {
            const bool there = (int) (b * 16 + j) < w && !gone;
#pragma unroll
            for (int h = 0; h < 8; ++h) x[h] = there ? x[h] : -INFINITY;
            vc = there ? vc : H2{0, 0};                      // (they are some other row's: if one is not finite, 0 times it is no 0)
        }
        lds_barrier();                                // the last batch's halves have been read
#pragma unroll
        for (int h = 0; h < 8; ++h) *(float*) (halves[wave][0][h] + side * 512 + j * 4) = x[h];
        *(_Float16*) (scales[wave][0][0] + side * 32 + j * 2) = vc.x; *(_Float16*) (scales[wave][1][0] + side * 32 + j * 2) = vc.y;
        lds_barrier();
        ra = na + part16; rb = nb + part16; kc = at<H2>(ks, own >> 5); vc = at<H2>(vs, own >> 5); gone = (own & GONE) != 0;
        want(b + 2);

        H16 p;                                               // of the lane's head and its query's sixteen cells
        {
            float t[8];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const F4 one = *(const F4*) (halves[0][0][0] + eight + i * 16), two = *(const F4*) (halves[1][0][0] + eight + i * 16);
#pragma unroll
                for (int e = 0; e < 4; ++e) t[i * 4 + e] = one[e] + two[e];
            }
            float most = fmaxf(fmaxf(fmaxf(t[0], t[1]), fmaxf(t[2], t[3])), fmaxf(fmaxf(t[4], t[5]), fmaxf(t[6], t[7])));
            most = fmaxf(most, of_other<1>(most));
            const bool more = most > top + 6.0f;             // so p stays at 2^8 or less, and p times a scale a finite FP16 number
            if (__builtin_amdgcn_ballot_w32(more) != 0) {
                const float now = more ? most : top, f = more ? __builtin_amdgcn_exp2f(top - now) : 1.0f;
                float fh[8];
                of_heads(f, fh);
                sum *= f; ones[0] *= f; ones[1] *= f; top = now;
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int h = 0; h < 8; ++h) acc[i][h] *= fh[h];
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) { const float e = __builtin_amdgcn_exp2f(t[i] - top + 2.0f); sum += e; p[i] = (_Float16) e; }
            W8 bits = __builtin_bit_cast(W8, p);
#pragma unroll
            for (int i = 0; i < 4; ++i) bits[4 + i] = __float_as_uint(of_other<1>(__uint_as_float(bits[i])));
            p = __builtin_bit_cast(H16, bits);
        }
        auto values = [&](int g) {
            const W4 s0 = *(const W4*) (scales[wave][g][0] + side * 32), s1 = *(const W4*) (scales[wave][g][0] + side * 32 + 16);
            const H16 pv = p * __builtin_bit_cast(H16, W8{s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w});
#pragma unroll
            for (int i = 0; i < 8; ++i) ones[g] = __builtin_amdgcn_fdot2(H2{pv[2 * i], pv[2 * i + 1]}, H2{(_Float16) 1.0f, (_Float16) 1.0f}, ones[g], false);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const W4 t = *(const W4*) (mem + c * 512 + (c >> 1) * 64 + lane * 16);
                acc[g * 4 + c] = multiply(pv, as_fp16(c & 1 ? t.zwxy : t), acc[g * 4 + c]);
            }
        };
        put_values(f0); fetch(f0, k, ra, rb); values(0);
        put_values(f1); fetch(f1, k + 64, ra, rb); values(1);
    }

    // over the sum of p, times the output gate, in FP16
    sum += of_other<1>(sum);
#pragma unroll
    for (int g = 0; g < 2; ++g) { const float o = of_other<1>(ones[g]); ones[g] = reads ? ones[g] : o; }       // (the sum of what the instruction took)
    float inv[8], off[2][8];
    of_heads(sum > 0.0f ? 16777216.0f / sum : 0.0f, inv);
#pragma unroll
    for (int g = 0; g < 2; ++g) of_heads(ones[g] * (-128.0f / 16777216.0f), off[g]);
    const Dev gates = dev(a.qf) + ((size_t) first * 16 + kvh * HEADS) * 2 * DIM * 4 + DIM * 4 + wave * (DIM / 2 * 4);
    __attribute__((address_space(1))) _Float16* const out = (__attribute__((address_space(1))) _Float16*) a.o16 + (size_t) first * a.ld16 + kvh * HEADS * DIM + wave * (DIM / 2);
    const uint32_t gate_at = me * 16 * 2 * DIM * 4 + j * 4, out_at = me * (uint32_t) a.ld16 + j;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        float g[8];
#pragma unroll
        for (int h = 0; h < 8; ++h) g[h] = at<float>(gates, gate_at + h * 2 * DIM * 4 + c * 64);
        keep();
#pragma unroll
        for (int h = 0; h < 8; ++h) out[out_at + h * DIM + c * 16] = (_Float16) ((acc[c][h] + off[c >> 2][h]) * inv[h] * (1.0f / (1.0f + expf(-g[h]))));
    }
#endif
}

// Per card: 0 not asked yet, 1 a gfx1100, 2 another card, or one where a launch failed.  (Another card's image has an empty kernel: never launch it there.)
std::atomic<int> g_pairs_card[64];

// On an RX 7900 (gfx1100), where the general program would run in its STRATA_PA_FAST=1 form: that switch set, and STRATA_PF_SWITCH_MIN_T queries or
// more.  STRATA_PA_PAIRS=0: the general matrix-core program there too.
bool pairs_gfx1100_on(int64_t n_q) {
    static const bool asked = [] { const char* const e = std::getenv("STRATA_PA_PAIRS"); return e == nullptr || e[0] != '0'; }();
    static const bool fast = [] { const char* const e = std::getenv("STRATA_PA_FAST"); return e != nullptr && e[0] == '1'; }();
    if (!asked || !fast) return false;
    static const int64_t min_q = [] { const char* const e = std::getenv("STRATA_PF_SWITCH_MIN_T"); return e != nullptr ? (int64_t) std::atoll(e) : (int64_t) 0; }();
    if (n_q < min_q) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (dev < 0 || dev >= 64) return false;
    int card = g_pairs_card[dev].load(std::memory_order_relaxed);
    if (card == 0) {
        cudaDeviceProp prop{};
        const bool ok = cudaGetDeviceProperties(&prop, dev) == cudaSuccess;
        if (!ok) (void) cudaGetLastError();
        card = ok && gfx_arch_is(prop.gcnArchName, "gfx1100") ? 1 : 2;
        g_pairs_card[dev].store(card, std::memory_order_relaxed);
        std::fprintf(stderr, "strata: STRATA_PA_PAIRS: the prompt attention for two queries at a time %s (%s, int8 KV)\n",
                     card == 1 ? "on" : "is for gfx1100 only: off", ok ? prop.gcnArchName : "unknown card");
    }
    return card == 1;
}

// False: not for these shapes, or too little scratch memory.
bool launch_pairs_gfx1100(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, const float* qf,
                          uint16_t* o16, int64_t ld16, int64_t n_q, void* scratch, uint64_t scratch_bytes, cudaStream_t st) {
    using namespace pairs1100;
    const Layout l = layout(n_q);
    if (s.head_dim != DIM || s.n_head_kv != 2 || s.n_head != 2 * HEADS || s.page_size != 4 || cap > (LIST / 16 - 3) * 16 || n_q > 65535 || scratch == nullptr ||
        (uint64_t) l.total > scratch_bytes)
        return false;
    const Args a{q, pools.k_q, pools.v_q, pools.k_scale, pools.v_scale, qf, o16, ld16, static_cast<uint8_t*>(scratch), l, (int) n_q,
                 16777216.0f * 1.4426950408889634f / 16.0f};
    pairs_rows_gfx1100_kernel<<<(unsigned) n_q, 256, 0, st>>>(ids, steps, pools.page_table, (int) cap, a);
    pairs_attn_gfx1100_kernel<<<dim3((unsigned) ((n_q + 1) / 2), 2), 64, 0, st>>>(a);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch_gated (pairs): %s; the general program runs from here on\n", cudaGetErrorString(e));
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) g_pairs_card[dev].store(2, std::memory_order_relaxed);
        return false;
    }
    strata::dispatch::Stats::get().note("qsa_pf_attn_pairs_gfx1100");
    return true;
}
#endif  // __HIPCC__
