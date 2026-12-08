// mmq_iu8.hip.cpp - microbench + parity + tile search for an int8 "MMQ-style" prompt GEMM on gfx11 (RDNA3), written from the math and the public
// WMMA semantics (LEADS.md B55 / L2 / L14 and the measured peaks of tools/pancake/probes/wmma_rate.hip.cpp: iu8 81.9 TOPS on the 7900 XT); NOT any
// third-party code, NOT wired into the engine.  Branch port/v0227-mmq (owner order 2026-12-06: "build the MMQ kernels, make sure to have a performance approach").
//
// WHAT       Y[e][n][m] = sum over 32-value blocks b of  ws[m][b] * xs[n][b] * dot_int8(w[m][b], x[n][b])   (+ the minimum term of the K-quant model)
//            for E experts of M weight rows x K values against N int8 activation rows each (the uniform-routing shape of one grouped prompt layer).
//            Two weight models (PROBE layouts, the decode cost is the real kind's, the byte layout is not GGUF's):
//              q8  int8 codes + a float scale per 32 values (Q8_0 class: IQ4_XS / IQ3_S / Q2_0 decode into the same int8 tile)
//              q4k 4-bit codes (byte j of a 16-byte block = value j | value j + 16 << 4), an integer scale and an integer minimum per 32 values, d / dmin per row:
//                  w = d sc q - dmin m, so  dot = d sc xs sum(q x) - dmin m xs sum(x)  (the Q4_K / Q5_K arithmetic; Q6_K is the same with 6-bit codes)
//            Kernels: dp4a   the baseline: the same LDS-staged tile, v_dot4 (sudot4) register tile of 4 x 4 outputs per thread (a PROBE baseline in the shape of
//                            the engine's i8_kernel, NOT that kernel: the engine's own path is timed by hip_prefill_expert_paths_bench, stage mqbench)
//                     wmma   v_wmma_i32_16x16x16_iu8 (gfx11 fragments: A lane l = row l % 16, 16 k; B lane l = column l % 16; D[2 i + l / 16][l % 16]),
//                            template tile search: WM x WN waves (8 per block) of TM x TN 16x16 fragments, a K stage of STG values (32 / 64), LDS double
//                            buffering with ONE barrier per stage, global loads of the next stage in registers while the current one multiplies.
//            Both kernels do the SAME float operations in the SAME order, so the two outputs must be BIT-IDENTICAL (parity line 1); both are compared with a
//            host double-precision reference built from the integer codes (parity line 2, relative RMS target 1e-6).
// ROOFLINE   per 32-value block and 16x16 tile: 2 WMMA (about 20 cycles each on a SIMD at the measured rate) against the float epilogue (8 cvt + 8 mul + 8 fma,
//            +16 for the minimum) and the decode; an LDS read of the A and B fragments is 1 KiB per WMMA unless a wave holds TM x TN fragments (512 B at 2 x 2).
//            The tuner reports TOPS against the measured 81.9 and GB/s of weight+activation bytes against ~800 GB/s.
// TIMING     weights rotate through ROT = 8 copies in ONE exactly sized allocation (offsets asserted in range, no allocation past the end), so a launch never
//            finds its weights in the 96 MiB Infinity Cache from the launch before; per cell: warm-up, 5 groups of REPS launches, the median group.
// BUILD      hipcc -O2 --offload-arch=gfx1100 tools/pancake/probes/mmq_iu8.hip.cpp -o mmq_iu8
// RUN        HIP_VISIBLE_DEVICES=0 ./mmq_iu8 --parity           (exit 0 pass, 1 mismatch, 77 no gfx11 device)
//            HIP_VISIBLE_DEVICES=0 ./mmq_iu8 --bench [--mode q8|q4k|both] [--m 1024 --k 2048 --e 32 --n 16,32,64,128,256,512,1024,2048]
//            HIP_VISIBLE_DEVICES=0 ./mmq_iu8 --tune --table mmq_tuning.txt   (every shape of the Qwen3.6 geometry: gate/up M 1024 K 2048, down M 2048 K 512)
// TABLE      lines `mmq_tuning v1` then `mode M K nmax config` (the config of the best wmma instance for N up to nmax; the last row of a shape has nmax 0 = the default
//            for larger / unseen N).  `--table-default` prints the table the probe ships with.  KILL line: best wmma < +15% over dp4a on a shape = stop for that shape.
// STATUS     device + host compile checked on the PC (clang 22 SDK, gfx1100); NEVER RUN (no GPU on the PC).  The 12 wmma instances' VGPR / spill / LDS table
//            is in the commit message of the branch (tools/pancake/box_queue/mq27/mq_isa.sh regenerates it).
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#define CK(x)                                                                                        \
    do {                                                                                             \
        hipError_t e_ = (x);                                                                         \
        if (e_ != hipSuccess) {                                                                      \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_));   \
            std::exit(1);                                                                            \
        }                                                                                            \
    } while (0)

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
#define MQ_GFX11 1
#else
#define MQ_GFX11 0
#endif

// the 32-value block loop of one stage: rolled by default (MEASURED on the PC compile: the unrolled form hoists both blocks' LDS reads, 222-256 VGPRs and up to 229 spilled
// for the Q4K / large tiles; rolled: 111-255 VGPRs, 0 spills but one 6-VGPR-short case); -DMQ_BLOCK_UNROLL_FULL unrolls it
#ifdef MQ_BLOCK_UNROLL_FULL
#define MQ_BLOCK_UNROLL _Pragma("unroll")
#else
#define MQ_BLOCK_UNROLL _Pragma("unroll 1")
#endif

typedef int i4v __attribute__((ext_vector_type(4)));
typedef int i8v __attribute__((ext_vector_type(8)));

enum Mode { Q8 = 0, Q4K = 1 };
constexpr int NT = 256;       // threads per block (8 waves of 32)
constexpr int ROT = 8;        // rotating weight copies

// ---------------------------------------------------------------------------------------------------------------------------------------------
// data (all pointers already offset to the expert / copy by the launch)
struct Args {
    const uint8_t* w;          // q8: int8 codes [E][M][K];  q4k: packed [E][M][K / 2]
    const float* ws;           // q8: scale [E][M][KB]
    const uint8_t* wsc;        // q4k: integer scale [E][M][KB]
    const uint8_t* wmn;        // q4k: integer minimum [E][M][KB]
    const float* dr;           // q4k: d per row [E][M]
    const float* dmr;          // q4k: dmin per row [E][M]
    const int8_t* x;           // [E][N][K]
    const float* xs;           // [E][N][KB]
    const float* xsum;         // [E][N][KB] sum of the 32 codes (q4k)
    float* y;                  // [E][N][M]
    int M, K, N;
    size_t w_expert, ws_expert, d_expert;  // per-expert strides in elements of each array (w in bytes)
};

__device__ __forceinline__ int sdot4(int a, int b, int c) {
#if MQ_GFX11
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    return c;
#endif
}
__device__ __forceinline__ int sdot4u(int a_unsigned, int b, int c) {   // a unsigned bytes, b signed
#if MQ_GFX11
    return __builtin_amdgcn_sudot4(false, a_unsigned, true, b, c, false);
#else
    return c;
#endif
}

template <int MODE, int BM, int BN, int STG>
struct Tile {
    static constexpr int NB = STG / 32;                   // 32-value blocks per stage
    static constexpr int LDW = STG + 16;                  // bytes per LDS row (16-byte reads: 8 lanes of a 16-lane group hit 8 different bank quads)
    static constexpr int W_CHUNKS = MODE == Q8 ? BM * STG / 16 : BM * (STG / 32);   // q8: 16-byte pieces of codes; q4k: one 16-byte piece = 32 codes
    static constexpr int X_CHUNKS = BN * STG / 16;
    static constexpr int WPT = (W_CHUNKS + NT - 1) / NT;
    static constexpr int XPT = (X_CHUNKS + NT - 1) / NT;
    static constexpr int WI = BM * NB, XI = BN * NB;      // scale items per stage
    static_assert(WI <= NT && XI <= NT, "one scale item per thread");
    static constexpr int SM_BYTES = 2 * (BM + BN) * LDW + 2 * 2 * (BM * NB + BM * NB * (MODE == Q4K) + BN * NB + BN * NB * (MODE == Q4K)) * 4;
};

// loads one stage into registers, stores it (decoded to int8) into LDS buffer `buf`
template <int MODE, int BM, int BN, int STG>
struct Stager {
    using T = Tile<MODE, BM, BN, STG>;
    uint4 rw[T::WPT];
    uint4 rx[T::XPT];
    float rws, rwm, rxs, rxm;
    int wrow[T::WPT], wpart[T::WPT], xrow[T::XPT], xpart[T::XPT];
    int tid, m0, n0;
    Args a;

    __device__ __forceinline__ void init(const Args& ar, int t, int mm, int nn) {
        a = ar; tid = t; m0 = mm; n0 = nn;
#pragma unroll
        for (int j = 0; j < T::WPT; ++j) {
            const int c = tid + NT * j;
            if constexpr (MODE == Q8) { wrow[j] = c / (STG / 16); wpart[j] = c % (STG / 16); }
            else { wrow[j] = c / T::NB; wpart[j] = c % T::NB; }
        }
#pragma unroll
        for (int j = 0; j < T::XPT; ++j) { const int c = tid + NT * j; xrow[j] = c / (STG / 16); xpart[j] = c % (STG / 16); }
    }
    __device__ __forceinline__ void load(int s) {
        const Args& ar = a;
        const int k0 = s * STG, KB = ar.K / 32;
#pragma unroll
        for (int j = 0; j < T::WPT; ++j) {
            const int c = tid + NT * j;
            if (c < T::W_CHUNKS) {
                const int row = min(m0 + wrow[j], ar.M - 1);
                if constexpr (MODE == Q8) rw[j] = *reinterpret_cast<const uint4*>(ar.w + (size_t) row * ar.K + k0 + wpart[j] * 16);
                else rw[j] = *reinterpret_cast<const uint4*>(ar.w + (size_t) row * (ar.K / 2) + (size_t) (k0 / 32 + wpart[j]) * 16);
            }
        }
#pragma unroll
        for (int j = 0; j < T::XPT; ++j) {
            const int c = tid + NT * j;
            if (c < T::X_CHUNKS) {
                const int row = min(n0 + xrow[j], ar.N - 1);
                rx[j] = *reinterpret_cast<const uint4*>(ar.x + (size_t) row * ar.K + k0 + xpart[j] * 16);
            }
        }
        if (tid < T::WI) {
            const int row = min(m0 + tid / T::NB, ar.M - 1), b = k0 / 32 + tid % T::NB;
            if constexpr (MODE == Q8) rws = ar.ws[(size_t) row * KB + b];
            else {
                rws = ar.dr[row] * (float) ar.wsc[(size_t) row * KB + b];
                rwm = ar.dmr[row] * (float) ar.wmn[(size_t) row * KB + b];
            }
        }
        if (tid < T::XI) {
            const int row = min(n0 + tid / T::NB, ar.N - 1), b = k0 / 32 + tid % T::NB;
            rxs = ar.xs[(size_t) row * KB + b];
            if constexpr (MODE == Q4K) rxm = ar.xsum[(size_t) row * KB + b];
        }
    }
    __device__ __forceinline__ void store(uint8_t* wl, uint8_t* xl, float* wsl, float* wml, float* xsl, float* xml) {
#pragma unroll
        for (int j = 0; j < T::WPT; ++j) {
            const int c = tid + NT * j;
            if (c < T::W_CHUNKS) {
                if constexpr (MODE == Q8) {
                    *reinterpret_cast<uint4*>(wl + wrow[j] * T::LDW + wpart[j] * 16) = rw[j];
                } else {   // 16 bytes = 32 codes: byte i = value i (low nibble) | value i + 16 (high nibble)
                    const uint4 r = rw[j];
                    uint4 lo, hi;
                    lo.x = r.x & 0x0F0F0F0Fu; lo.y = r.y & 0x0F0F0F0Fu; lo.z = r.z & 0x0F0F0F0Fu; lo.w = r.w & 0x0F0F0F0Fu;
                    hi.x = (r.x >> 4) & 0x0F0F0F0Fu; hi.y = (r.y >> 4) & 0x0F0F0F0Fu; hi.z = (r.z >> 4) & 0x0F0F0F0Fu; hi.w = (r.w >> 4) & 0x0F0F0F0Fu;
                    uint8_t* d = wl + wrow[j] * T::LDW + wpart[j] * 32;
                    *reinterpret_cast<uint4*>(d) = lo;
                    *reinterpret_cast<uint4*>(d + 16) = hi;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < T::XPT; ++j) {
            const int c = tid + NT * j;
            if (c < T::X_CHUNKS) *reinterpret_cast<uint4*>(xl + xrow[j] * T::LDW + xpart[j] * 16) = rx[j];
        }
        if (tid < T::WI) { wsl[tid] = rws; if constexpr (MODE == Q4K) wml[tid] = rwm; }
        if (tid < T::XI) { xsl[tid] = rxs; if constexpr (MODE == Q4K) xml[tid] = rxm; }
    }
};

// LDS carve-up of one buffer pair
template <int MODE, int BM, int BN, int STG>
struct Lds {
    using T = Tile<MODE, BM, BN, STG>;
    uint8_t* wl[2]; uint8_t* xl[2]; float* wsl[2]; float* wml[2]; float* xsl[2]; float* xml[2];
    __device__ __forceinline__ explicit Lds(uint8_t* base) {
        uint8_t* p = base;
        for (int b = 0; b < 2; ++b) { wl[b] = p; p += BM * T::LDW; xl[b] = p; p += BN * T::LDW; }
        for (int b = 0; b < 2; ++b) {
            wsl[b] = reinterpret_cast<float*>(p); p += BM * T::NB * 4;
            wml[b] = reinterpret_cast<float*>(p); p += (MODE == Q4K ? BM * T::NB * 4 : 0);
            xsl[b] = reinterpret_cast<float*>(p); p += BN * T::NB * 4;
            xml[b] = reinterpret_cast<float*>(p); p += (MODE == Q4K ? BN * T::NB * 4 : 0);
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------------------------------------
// the WMMA kernel: WM x WN = 8 waves, each TM x TN fragments of 16 x 16; grid (ceil(M / BM), ceil(N / BN), E)
template <int MODE, int WM, int WN, int TM, int TN, int STG>
__global__ void __launch_bounds__(NT) mmq_wmma_kernel(const Args a) {
#if MQ_GFX11
    static_assert(WM * WN == 8, "8 waves");
    constexpr int BM = WM * TM * 16, BN = WN * TN * 16;
    using T = Tile<MODE, BM, BN, STG>;
    __shared__ __align__(16) uint8_t smem[T::SM_BYTES];
    Lds<MODE, BM, BN, STG> L(smem);
    const int e = blockIdx.z, m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
    Args ar = a;
    ar.w += (size_t) e * a.w_expert;
    if constexpr (MODE == Q8) ar.ws += (size_t) e * a.ws_expert;
    else { ar.wsc += (size_t) e * a.ws_expert; ar.wmn += (size_t) e * a.ws_expert; ar.dr += (size_t) e * a.d_expert; ar.dmr += (size_t) e * a.d_expert; }
    ar.x += (size_t) e * a.N * a.K;
    ar.xs += (size_t) e * a.N * (a.K / 32);
    ar.xsum += (size_t) e * a.N * (a.K / 32);
    ar.y += (size_t) e * a.N * a.M;

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave % WM, wn = wave / WM;
    const int NS = a.K / STG;
    Stager<MODE, BM, BN, STG> st;
    st.init(ar, tid, m0, n0);
    float acc[TM][TN][8];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int q = 0; q < 8; ++q) acc[i][j][q] = 0.0f;
    st.load(0);
    st.store(L.wl[0], L.xl[0], L.wsl[0], L.wml[0], L.xsl[0], L.xml[0]);
    __syncthreads();
    for (int s = 0; s < NS; ++s) {
        const int cur = s & 1;
        if (s + 1 < NS) st.load(s + 1);
        MQ_BLOCK_UNROLL
        for (int b = 0; b < T::NB; ++b) {
            i4v af[TM][2], bf[TN][2];
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const uint8_t* p = L.wl[cur] + (wm * TM * 16 + i * 16 + l16) * T::LDW + b * 32;
                const uint4 u0 = *reinterpret_cast<const uint4*>(p), u1 = *reinterpret_cast<const uint4*>(p + 16);
                af[i][0] = i4v{(int) u0.x, (int) u0.y, (int) u0.z, (int) u0.w};
                af[i][1] = i4v{(int) u1.x, (int) u1.y, (int) u1.z, (int) u1.w};
            }
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const uint8_t* p = L.xl[cur] + (wn * TN * 16 + j * 16 + l16) * T::LDW + b * 32;
                const uint4 u0 = *reinterpret_cast<const uint4*>(p), u1 = *reinterpret_cast<const uint4*>(p + 16);
                bf[j][0] = i4v{(int) u0.x, (int) u0.y, (int) u0.z, (int) u0.w};
                bf[j][1] = i4v{(int) u1.x, (int) u1.y, (int) u1.z, (int) u1.w};
            }
            float xsv[TN], xmv[TN];
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                xsv[j] = L.xsl[cur][(wn * TN * 16 + j * 16 + l16) * T::NB + b];
                xmv[j] = MODE == Q4K ? L.xml[cur][(wn * TN * 16 + j * 16 + l16) * T::NB + b] : 0.0f;
            }
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                float wsv[8], wmv[8];
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const int row = wm * TM * 16 + i * 16 + 2 * q + hi;
                    wsv[q] = L.wsl[cur][row * T::NB + b];
                    wmv[q] = MODE == Q4K ? L.wml[cur][row * T::NB + b] : 0.0f;
                }
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const i8v z = i8v{0, 0, 0, 0, 0, 0, 0, 0};
                    // q4k: the codes are unsigned (A unsigned), q8: signed
                    i8v d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(MODE == Q8, af[i][0], true, bf[j][0], z, false);
                    d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(MODE == Q8, af[i][1], true, bf[j][1], d, false);
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        acc[i][j][q] = fmaf(wsv[q] * xsv[j], (float) d[q], acc[i][j][q]);
                        if constexpr (MODE == Q4K) acc[i][j][q] = fmaf(-wmv[q] * xsv[j], xmv[j], acc[i][j][q]);
                    }
                }
            }
        }
        if (s + 1 < NS) st.store(L.wl[cur ^ 1], L.xl[cur ^ 1], L.wsl[cur ^ 1], L.wml[cur ^ 1], L.xsl[cur ^ 1], L.xml[cur ^ 1]);
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + wn * TN * 16 + j * 16 + l16;
            if (n < a.N) {
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const int m = m0 + wm * TM * 16 + i * 16 + 2 * q + hi;
                    if (m < a.M) ar.y[(size_t) n * a.M + m] = acc[i][j][q];
                }
            }
        }
#endif
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// the dp4a baseline: BM = BN = 64, a thread owns 4 weight rows x 4 activation rows; the same stager, the same float operations in the same order
template <int MODE, int STG>
__global__ void __launch_bounds__(NT) mmq_dp4a_kernel(const Args a) {
#if MQ_GFX11
    constexpr int BM = 64, BN = 64;
    using T = Tile<MODE, BM, BN, STG>;
    __shared__ __align__(16) uint8_t smem[T::SM_BYTES];
    Lds<MODE, BM, BN, STG> L(smem);
    const int e = blockIdx.z, m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
    Args ar = a;
    ar.w += (size_t) e * a.w_expert;
    if constexpr (MODE == Q8) ar.ws += (size_t) e * a.ws_expert;
    else { ar.wsc += (size_t) e * a.ws_expert; ar.wmn += (size_t) e * a.ws_expert; ar.dr += (size_t) e * a.d_expert; ar.dmr += (size_t) e * a.d_expert; }
    ar.x += (size_t) e * a.N * a.K;
    ar.xs += (size_t) e * a.N * (a.K / 32);
    ar.xsum += (size_t) e * a.N * (a.K / 32);
    ar.y += (size_t) e * a.N * a.M;
    const int tid = threadIdx.x, tm = (tid & 15) * 4, tn = (tid >> 4) * 4;
    const int NS = a.K / STG;
    Stager<MODE, BM, BN, STG> st;
    st.init(ar, tid, m0, n0);
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    st.load(0);
    st.store(L.wl[0], L.xl[0], L.wsl[0], L.wml[0], L.xsl[0], L.xml[0]);
    __syncthreads();
    for (int s = 0; s < NS; ++s) {
        const int cur = s & 1;
        if (s + 1 < NS) st.load(s + 1);
        MQ_BLOCK_UNROLL
        for (int b = 0; b < T::NB; ++b) {
            float wsv[4], wmv[4], xsv[4], xmv[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                wsv[i] = L.wsl[cur][(tm + i) * T::NB + b];
                wmv[i] = MODE == Q4K ? L.wml[cur][(tm + i) * T::NB + b] : 0.0f;
                xsv[i] = L.xsl[cur][(tn + i) * T::NB + b];
                xmv[i] = MODE == Q4K ? L.xml[cur][(tn + i) * T::NB + b] : 0.0f;
            }
            int dot[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) dot[i][j] = 0;
#pragma unroll
            for (int c = 0; c < 8; ++c) {   // 8 dwords of 4 codes = 32 values
                int wv[4], xv[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    wv[i] = *reinterpret_cast<const int*>(L.wl[cur] + (tm + i) * T::LDW + b * 32 + c * 4);
                    xv[i] = *reinterpret_cast<const int*>(L.xl[cur] + (tn + i) * T::LDW + b * 32 + c * 4);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) dot[i][j] = MODE == Q8 ? sdot4(wv[i], xv[j], dot[i][j]) : sdot4u(wv[i], xv[j], dot[i][j]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = fmaf(wsv[i] * xsv[j], (float) dot[i][j], acc[i][j]);
                    if constexpr (MODE == Q4K) acc[i][j] = fmaf(-wmv[i] * xsv[j], xmv[j], acc[i][j]);
                }
        }
        if (s + 1 < NS) st.store(L.wl[cur ^ 1], L.xl[cur ^ 1], L.wsl[cur ^ 1], L.wml[cur ^ 1], L.xsl[cur ^ 1], L.xml[cur ^ 1]);
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int m = m0 + tm + i, n = n0 + tn + j;
            if (m < a.M && n < a.N) ar.y[(size_t) n * a.M + m] = acc[i][j];
        }
#endif
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// instance table
struct Inst {
    const char* name;
    int bm, bn, stg;
    void (*launch[2])(const Args&, int, hipStream_t);   // [mode]
};
#define MQ_WMMA_LAUNCH(MODE, WM, WN, TM, TN, STG)                                                                                              \
    [](const Args& a, int E, hipStream_t s) {                                                                                                  \
        constexpr int BM = WM * TM * 16, BN = WN * TN * 16;                                                                                    \
        dim3 g((a.M + BM - 1) / BM, (a.N + BN - 1) / BN, E);                                                                                   \
        mmq_wmma_kernel<MODE, WM, WN, TM, TN, STG><<<g, NT, 0, s>>>(a);                                                                        \
    }
#define MQ_INST(NAME, WM, WN, TM, TN, STG) \
    { NAME, WM * TM * 16, WN * TN * 16, STG, { MQ_WMMA_LAUNCH(Q8, WM, WN, TM, TN, STG), MQ_WMMA_LAUNCH(Q4K, WM, WN, TM, TN, STG) } }
static const Inst kInst[] = {
    MQ_INST("w128x64s64", 4, 2, 2, 2, 64),   // the engine's native_w11 tile shape (128 rows x 64 tokens, 2 x 2 fragments a wave)
    MQ_INST("w64x128s64", 2, 4, 2, 2, 64),
    MQ_INST("w64x64s64", 4, 2, 1, 2, 64),
    MQ_INST("w128x128s64", 4, 2, 2, 4, 64),
    MQ_INST("w128x128b", 2, 4, 4, 2, 64),
    MQ_INST("w128x64s32", 4, 2, 2, 2, 32),
    MQ_INST("w64x64s32", 4, 2, 1, 2, 32),
    MQ_INST("w128x128s32", 4, 2, 2, 4, 32),
};
constexpr int kNInst = (int) (sizeof(kInst) / sizeof(kInst[0]));

static void launch_dp4a(int mode, const Args& a, int E, hipStream_t s) {
    dim3 g((a.M + 63) / 64, (a.N + 63) / 64, E);
    if (mode == Q8) mmq_dp4a_kernel<Q8, 64><<<g, NT, 0, s>>>(a);
    else mmq_dp4a_kernel<Q4K, 64><<<g, NT, 0, s>>>(a);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// host: data, reference, timing
struct Buf {
    void* p = nullptr;
    size_t bytes = 0;
    template <typename T> T* as() const { return (T*) p; }
};
static Buf dalloc(size_t bytes) {
    Buf b;
    b.bytes = bytes;
    CK(hipMalloc(&b.p, bytes));   // EXACT size: every later offset is asserted inside [0, bytes)
    return b;
}
template <typename T> static Buf upload(const std::vector<T>& v) {
    Buf b = dalloc(v.size() * sizeof(T));
    CK(hipMemcpy(b.p, v.data(), b.bytes, hipMemcpyHostToDevice));
    return b;
}

struct Problem {
    int mode, M, K, N, E;
    size_t w_expert, ws_expert, d_expert;   // per expert, in bytes / elements
    size_t w_copy, ws_copy, d_copy;         // one rotation copy (all experts), same units
    Buf w, ws, wsc, wmn, dr, dmr, x, xs, xsum, y, y2;
    std::vector<int8_t> hw8, hx;            // host codes (q8: weights int8 of copy 0; q4k: unsigned nibbles, one per byte)
    std::vector<float> hws, hxs, hd, hdm;
    std::vector<uint8_t> hsc, hmn;
};

static Problem make_problem(int mode, int M, int K, int N, int E, uint32_t seed, bool keep_host) {
    Problem p{};
    p.mode = mode; p.M = M; p.K = K; p.N = N; p.E = E;
    const int KB = K / 32;
    std::mt19937 rng(seed);
    auto ri = [&](int lo, int hi) { return (int) (rng() % (uint32_t) (hi - lo + 1)) + lo; };
    auto rf = [&](float lo, float hi) { return lo + (hi - lo) * (float) (rng() & 0xFFFFFF) / 16777216.0f; };
    p.w_expert = mode == Q8 ? (size_t) M * K : (size_t) M * K / 2;
    p.ws_expert = (size_t) M * KB;
    p.d_expert = (size_t) M;
    p.w_copy = p.w_expert * E; p.ws_copy = p.ws_expert * E; p.d_copy = p.d_expert * E;
    // one random copy, replicated ROT times into the single exactly-sized allocation
    std::vector<uint8_t> w1(p.w_copy);
    std::vector<float> ws1(mode == Q8 ? p.ws_copy : 0);
    std::vector<uint8_t> sc1(mode == Q4K ? p.ws_copy : 0), mn1(mode == Q4K ? p.ws_copy : 0);
    std::vector<float> d1(mode == Q4K ? p.d_copy : 0), dm1(mode == Q4K ? p.d_copy : 0);
    for (size_t i = 0; i < w1.size(); ++i) w1[i] = (uint8_t) (mode == Q8 ? ri(-127, 127) : ri(0, 255));
    for (auto& v : ws1) v = rf(0.002f, 0.02f);
    for (auto& v : sc1) v = (uint8_t) ri(1, 63);
    for (auto& v : mn1) v = (uint8_t) ri(0, 63);
    for (auto& v : d1) v = rf(0.0005f, 0.004f);
    for (auto& v : dm1) v = rf(0.0005f, 0.004f);
    auto rep = [&](const std::vector<uint8_t>& v) {
        std::vector<uint8_t> big(v.size() * ROT);
        for (int r = 0; r < ROT; ++r) std::memcpy(big.data() + (size_t) r * v.size(), v.data(), v.size());
        return big;
    };
    p.w = upload(rep(w1));
    if (mode == Q8) {
        std::vector<float> big(ws1.size() * ROT);
        for (int r = 0; r < ROT; ++r) std::memcpy(big.data() + (size_t) r * ws1.size(), ws1.data(), ws1.size() * 4);
        p.ws = upload(big);
    } else {
        p.wsc = upload(rep(sc1)); p.wmn = upload(rep(mn1));
        std::vector<float> bd(d1.size() * ROT), bm(dm1.size() * ROT);
        for (int r = 0; r < ROT; ++r) {
            std::memcpy(bd.data() + (size_t) r * d1.size(), d1.data(), d1.size() * 4);
            std::memcpy(bm.data() + (size_t) r * dm1.size(), dm1.data(), dm1.size() * 4);
        }
        p.dr = upload(bd); p.dmr = upload(bm);
    }
    std::vector<int8_t> x((size_t) E * N * K);
    std::vector<float> xs((size_t) E * N * KB), xsum((size_t) E * N * KB);
    for (size_t i = 0; i < x.size(); ++i) x[i] = (int8_t) ri(-127, 127);
    for (auto& v : xs) v = rf(0.005f, 0.05f);
    for (size_t r = 0; r < (size_t) E * N; ++r)
        for (int b = 0; b < KB; ++b) {
            int s = 0;
            for (int i = 0; i < 32; ++i) s += x[r * K + (size_t) b * 32 + i];
            xsum[r * KB + b] = (float) s;
        }
    p.x = upload(x); p.xs = upload(xs); p.xsum = upload(xsum);
    p.y = dalloc((size_t) E * N * M * 4); p.y2 = dalloc((size_t) E * N * M * 4);
    if (keep_host) {   // the host reference reads copy 0
        p.hw8.assign(w1.begin(), w1.end());
        p.hx = x; p.hws = ws1; p.hxs = xs; p.hd = d1; p.hdm = dm1; p.hsc = sc1; p.hmn = mn1;
    }
    return p;
}

static Args args_for(const Problem& p, int copy) {
    if (copy < 0 || copy >= ROT) { std::fprintf(stderr, "rotation copy %d out of range\n", copy); std::exit(1); }
    Args a{};
    const size_t wo = (size_t) copy * p.w_copy, so = (size_t) copy * p.ws_copy, dd = (size_t) copy * p.d_copy;
    if (wo + p.w_copy > p.w.bytes) { std::fprintf(stderr, "weight offset past the allocation\n"); std::exit(1); }
    a.w = p.w.as<uint8_t>() + wo;
    if (p.mode == Q8) {
        if ((so + p.ws_copy) * 4 > p.ws.bytes) { std::fprintf(stderr, "scale offset past the allocation\n"); std::exit(1); }
        a.ws = p.ws.as<float>() + so;
    } else {
        if (so + p.ws_copy > p.wsc.bytes || (dd + p.d_copy) * 4 > p.dr.bytes) { std::fprintf(stderr, "scale offset past the allocation\n"); std::exit(1); }
        a.wsc = p.wsc.as<uint8_t>() + so; a.wmn = p.wmn.as<uint8_t>() + so;
        a.dr = p.dr.as<float>() + dd; a.dmr = p.dmr.as<float>() + dd;
    }
    a.x = p.x.as<int8_t>(); a.xs = p.xs.as<float>(); a.xsum = p.xsum.as<float>(); a.y = p.y.as<float>();
    a.M = p.M; a.K = p.K; a.N = p.N;
    a.w_expert = p.w_expert; a.ws_expert = p.ws_expert; a.d_expert = p.d_expert;
    return a;
}

// double reference of one output (copy 0): the same integer dots, double sums
static double ref_one(const Problem& p, int e, int n, int m) {
    const int KB = p.K / 32;
    double acc = 0.0;
    for (int b = 0; b < KB; ++b) {
        long dot = 0, xsum = 0;
        for (int i = 0; i < 32; ++i) {
            const int k = b * 32 + i;
            int w;
            if (p.mode == Q8) w = (int8_t) p.hw8[((size_t) e * p.M + m) * p.K + k];
            else {
                const uint8_t byte = (uint8_t) p.hw8[((size_t) e * p.M + m) * (p.K / 2) + (size_t) b * 16 + (i & 15)];
                w = i < 16 ? (byte & 15) : (byte >> 4);
            }
            const int x = p.hx[((size_t) e * p.N + n) * p.K + k];
            dot += (long) w * x;
            xsum += x;
        }
        const double xs = p.hxs[((size_t) e * p.N + n) * KB + b];
        if (p.mode == Q8) acc += (double) p.hws[((size_t) e * p.M + m) * KB + b] * xs * (double) dot;
        else {
            const size_t ri = (size_t) e * p.M + m;
            acc += (double) p.hd[ri] * p.hsc[ri * KB + b] * xs * (double) dot - (double) p.hdm[ri] * p.hmn[ri * KB + b] * xs * (double) xsum;
        }
    }
    return acc;
}

static float time_launch(const std::function<void(int)>& fn, int reps) {
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    for (int i = 0; i < 3; ++i) fn(i);   // warm-up
    CK(hipDeviceSynchronize());
    std::vector<float> g;
    for (int grp = 0; grp < 5; ++grp) {
        CK(hipEventRecord(e0));
        for (int i = 0; i < reps; ++i) fn(grp * reps + i);
        CK(hipEventRecord(e1));
        CK(hipEventSynchronize(e1));
        float ms = 0;
        CK(hipEventElapsedTime(&ms, e0, e1));
        g.push_back(ms / reps);
    }
    std::sort(g.begin(), g.end());
    CK(hipEventDestroy(e0)); CK(hipEventDestroy(e1));
    return g[g.size() / 2];
}

static int parity(int mode, int M, int K, int N, int E) {
    Problem p = make_problem(mode, M, K, N, E, 12345u, true);
    const Args a = args_for(p, 0);
    hipStream_t s = 0;
    launch_dp4a(mode, a, E, s);
    CK(hipGetLastError());
    CK(hipDeviceSynchronize());
    std::vector<float> yb((size_t) E * N * M);
    CK(hipMemcpy(yb.data(), p.y.p, yb.size() * 4, hipMemcpyDeviceToHost));
    // host reference on a deterministic sample
    std::mt19937 rng(7);
    double num = 0, den = 0;
    for (int t = 0; t < 2000; ++t) {
        const int e = rng() % E, n = rng() % N, m = rng() % M;
        const double r = ref_one(p, e, n, m), v = yb[((size_t) e * N + n) * M + m];
        num += (v - r) * (v - r); den += r * r;
    }
    const double rms = std::sqrt(num / std::max(den, 1e-30));
    int bad = 0;
    std::printf("PARITY %s M=%d K=%d N=%d E=%d  dp4a vs host double: rel RMS %.3e %s\n", mode == Q8 ? "q8" : "q4k", M, K, N, E, rms, rms < 1e-5 ? "ok" : "FAIL");
    if (rms >= 1e-5) bad = 1;
    for (int i = 0; i < kNInst; ++i) {
        CK(hipMemset(p.y2.p, 0xFF, p.y2.bytes));
        Args a2 = a; a2.y = p.y2.as<float>();
        kInst[i].launch[mode](a2, E, s);
        CK(hipGetLastError());
        CK(hipDeviceSynchronize());
        std::vector<float> yw(yb.size());
        CK(hipMemcpy(yw.data(), p.y2.p, yw.size() * 4, hipMemcpyDeviceToHost));
        size_t diff = 0;
        for (size_t j = 0; j < yb.size(); ++j) diff += std::memcmp(&yb[j], &yw[j], 4) != 0;
        std::printf("PARITY %s %-12s wmma vs dp4a: %zu of %zu outputs differ in bits %s\n", mode == Q8 ? "q8" : "q4k", kInst[i].name, diff, yb.size(), diff == 0 ? "ok" : "FAIL");
        if (diff) bad = 1;
    }
    return bad;
}

// one cell: time dp4a and every wmma instance; returns the best instance index (or -1)
static int bench_cell(int mode, int M, int K, int N, int E, int reps, FILE* tune_out, double* best_ratio) {
    Problem p = make_problem(mode, M, K, N, E, 99u, false);
    const double ops = 2.0 * M * K * (double) N * E;
    const double bytes = (double) E * ((mode == Q8 ? (double) M * K + (double) M * K / 8 : (double) M * K / 2 + (double) M * K / 16 + 8.0 * M) + (double) N * K + (double) N * K / 8);
    const float t0 = time_launch([&](int i) { launch_dp4a(mode, args_for(p, i % ROT), E, 0); }, reps);
    CK(hipGetLastError());
    std::printf("CELL %s M=%d K=%d N=%d E=%d dp4a %.3f ms %.1f TOPS %.0f GB/s\n", mode == Q8 ? "q8" : "q4k", M, K, N, E, t0, ops / t0 / 1e9, bytes / t0 / 1e6);
    int best = -1;
    float bt = 1e30f;
    for (int i = 0; i < kNInst; ++i) {
        const float t = time_launch([&](int r) { kInst[i].launch[mode](args_for(p, r % ROT), E, 0); }, reps);
        CK(hipGetLastError());
        std::printf("CELL %s M=%d K=%d N=%d E=%d %-12s %.3f ms %.1f TOPS (%.0f%% of 81.9) %.0f GB/s  x%.2f vs dp4a\n", mode == Q8 ? "q8" : "q4k", M, K, N, E, kInst[i].name, t,
                    ops / t / 1e9, 100.0 * ops / t / 1e9 / 81.9, bytes / t / 1e6, t0 / t);
        if (t < bt) { bt = t; best = i; }
    }
    *best_ratio = t0 / bt;
    std::printf("KILL?  %s M=%d K=%d N=%d: best wmma %s x%.2f vs dp4a baseline %s\n", mode == Q8 ? "q8" : "q4k", M, K, N, kInst[best].name, t0 / bt, t0 / bt < 1.15 ? "(< +15%: STOP for this shape)" : "(>= +15%)");
    (void) tune_out;
    return best;
}

static std::vector<int> parse_list(const char* s) {
    std::vector<int> v;
    for (const char* p = s; *p;) { v.push_back(std::atoi(p)); while (*p && *p != ',') ++p; if (*p == ',') ++p; }
    return v;
}

int main(int argc, char** argv) {
    bool do_parity = false, do_bench = false, do_tune = false;
    int mode_sel = 2, M = 1024, K = 2048, E = 32, reps = 10;
    std::vector<int> ns = {16, 32, 64, 128, 256, 512, 1024, 2048};
    const char* table = nullptr;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nxt = [&]() { return i + 1 < argc ? argv[++i] : (const char*) "0"; };
        if (a == "--parity") do_parity = true;
        else if (a == "--bench") do_bench = true;
        else if (a == "--tune") do_tune = true;
        else if (a == "--mode") { const std::string m = nxt(); mode_sel = m == "q8" ? 0 : m == "q4k" ? 1 : 2; }
        else if (a == "--m") M = std::atoi(nxt());
        else if (a == "--k") K = std::atoi(nxt());
        else if (a == "--e") E = std::atoi(nxt());
        else if (a == "--reps") reps = std::atoi(nxt());
        else if (a == "--n") ns = parse_list(nxt());
        else if (a == "--table") table = nxt();
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    int nd = 0;
    if (hipGetDeviceCount(&nd) != hipSuccess || nd == 0) { std::printf("no device: skipped\n"); return 77; }
    hipDeviceProp_t prop{};
    CK(hipGetDeviceProperties(&prop, 0));
    std::printf("device %s (%s), %d CUs\n", prop.name, prop.gcnArchName, prop.multiProcessorCount);
    if (std::strncmp(prop.gcnArchName, "gfx11", 5) != 0) { std::printf("gfx11 only: skipped\n"); return 77; }
    if (K % 64 != 0 || M % 16 != 0) { std::fprintf(stderr, "K must be a multiple of 64 and M of 16\n"); return 2; }
    int rc = 0;
    if (do_parity) {
        for (int mode = 0; mode < 2; ++mode) {
            if (mode_sel != 2 && mode != mode_sel) continue;
            rc |= parity(mode, 192, 512, 100, 3);    // tails: M not a tile multiple, N not a tile multiple
            rc |= parity(mode, 1024, 2048, 130, 2);
            rc |= parity(mode, 2048, 512, 33, 2);
        }
        std::printf(rc ? "PARITY FAIL\n" : "PARITY PASS\n");
    }
    if (do_bench) {
        for (int mode = 0; mode < 2; ++mode) {
            if (mode_sel != 2 && mode != mode_sel) continue;
            for (int n : ns) { double r; bench_cell(mode, M, K, n, E, reps, nullptr, &r); }
        }
    }
    if (do_tune) {
        // the shapes of the Qwen3.6 geometry (n_embd 2048, n_ff 512): gate+up rows 1024 x K 2048, down rows 2048 x K 512
        struct Shape { int M, K; };
        const Shape shapes[] = {{1024, 2048}, {2048, 512}};
        FILE* f = table ? std::fopen(table, "w") : stdout;
        if (!f) { std::fprintf(stderr, "cannot write %s\n", table); return 1; }
        std::fprintf(f, "mmq_tuning v1\n");
        for (int mode = 0; mode < 2; ++mode) {
            if (mode_sel != 2 && mode != mode_sel) continue;
            for (const Shape& sh : shapes) {
                int last = -1;
                for (size_t t = 0; t < ns.size(); ++t) {
                    double r = 0;
                    const int b = bench_cell(mode, sh.M, sh.K, ns[t], E, reps, f, &r);
                    std::fprintf(f, "%s %d %d %d %s\n", mode == Q8 ? "q8" : "q4k", sh.M, sh.K, t + 1 < ns.size() ? ns[t] : 0, kInst[b].name);
                    last = b;
                }
                (void) last;
            }
        }
        if (table) std::fclose(f);
    }
    if (!do_parity && !do_bench && !do_tune) { std::printf("usage: --parity | --bench | --tune [--table FILE]\n"); return 2; }
    return rc;
}
