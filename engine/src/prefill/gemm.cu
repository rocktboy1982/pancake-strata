// src/prefill/gemm.cu - see include/strata/prefill/gemm.hpp.
#include "strata/prefill/gemm.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/core/arch_defaults.hpp"   // prompt_f16_resolve (inline)
#include "strata/core/emulate.hpp"
#if defined(STRATA_DENSE_MMQ_BUILD) && defined(__HIPCC__)   // dense MMQ (HIP, -DSTRATA_MMQ=ON): the owner re-decision of T-1942, 2026-12-07
#include "strata/prefill/mmq_ids_margin.hpp"
#include "strata/prefill/moe_mmq.hpp"
#endif

#ifdef STRATA_USE_HIP
#include "wmma_gemm.h"
#endif

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if !defined(__HIPCC__)
#include "strata/prefill/dense_fp4_tc.hpp"
#endif
#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)
#include "gemm_mxfp8.cuh"
#endif

#include <algorithm>
#include <atomic>

#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
// The HIP compatibility shim maps CUDA shuffle spellings to Strata helpers.
// hipBLASLt's public headers declare native HIP shuffle functions, so keep
// those declarations from being macro-expanded in this translation unit.
#undef __shfl_xor_sync
#undef __shfl_down_sync
#undef __shfl_up_sync
#undef __shfl_sync
#undef __ballot_sync
#endif

#include <algorithm>
#include <cctype>
#include <initializer_list>
#include <climits>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include "strata/core/dispatch_stats.hpp"

// Per-shape dual dispatch (STRATA_PF_DISPATCH, default off): what pf_dispatch_route() answers for one prompt GEMM.  Defined here so the call sites in
// Gemm::f16 / Gemm::bf16 compile in every build (a build without hipBLASLt gets the stub that always answers kPfLegacy).
enum PfRoute { kPfLegacy = 0, kPfLibrary = 1, kPfDense = 2 };

#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
#include "hipblaslt_tuning.hpp"
#include "hipblaslt_policy.hpp"   // T2 / T3 / T4 (LEADS.md Part T): loud table miss, heuristic arm, warm-up; all default off
#include "hipblaslt_names.hpp"    // hipBLASLt program T2 (STRATA_HIPBLASLT_NAMEKEY): V3 rows resolved by solution-name hash; default off
#include "hipblaslt_autotune.hpp"  // hipBLASLt program T5 (STRATA_HIPBLASLT_AUTOTUNE): startup autotune of the shapes the table does not serve; default off
#include "pf_dispatch.hpp"         // per-shape dual dispatch (STRATA_PF_DISPATCH): library or our dense kernel from a measured table; default off
#include <chrono>
#include <vector>
#include <filesystem>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif
#include <hip/hip_runtime_api.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <map>
#include <mutex>
#include <set>
#include <tuple>
#endif
#if defined(__HIPCC__) && defined(STRATA_ROCBLAS_AVAILABLE)
#include "rocblas_tuning.hpp"
#include "strata/core/amd_community.hpp"
#include <hip/hip_runtime_api.h>
#include <rocblas/rocblas.h>
#include <filesystem>
#include <map>
#include <string>
#include <system_error>
#include <tuple>
#endif

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#endif

namespace strata::prefill {
namespace {
#if defined(__HIPCC__)
// STRATA_F16_RANGE (gemm_set_f16_range): the largest |value| and the count beyond 65504 / non-finite, for the BF16
// weights converted to FP16 (slot 0, bf16_to_f16_rows) and the FP16 GEMM outputs widened (slot 1, widen_rows_f16 -
// an output rocBLAS wrote as FP16 is Inf there, not saturated).  As the activation counter in kernels.cu.
__device__ int g_f16_range_on_g = 0;
__device__ unsigned g_f16_range_max_g[2] = {0, 0};
__device__ unsigned long long g_f16_range_over_g[2] = {0, 0};
__device__ __forceinline__ void f16_range_note_g(int k, float f) {
    const float a = fabsf(f);
    const unsigned bits = __float_as_uint(a);
    if (bits > g_f16_range_max_g[k]) atomicMax(&g_f16_range_max_g[k], bits);
    if (a > 65504.0f || isnan(f)) atomicAdd(&g_f16_range_over_g[k], 1ull);
}
// Y's rows, written by an FP16-out GEMM as FP16 at the start of each FP32 row (ldc = 2 ldy halves), widened in place.
// Float c overwrites halves 2c and 2c+1, so a row is walked from its end in blocks: a block's halves are read into
// registers, the block syncs, then writes its floats - which only cover halves of blocks already read.
// STRATA_DBG_NAN: the FP16 outputs that are not finite (an FP32-accumulated sum past 65504 becomes inf in FP16).
__device__ unsigned long long g_f16_nonfinite = 0;
__global__ void widen_rows_f16(float* __restrict__ Y, int64_t n, int64_t ldy, int count_nonfinite) {
    float* y = Y + (int64_t) blockIdx.x * ldy;
    const __half* h = reinterpret_cast<const __half*>(y);
    const int64_t nb = (n + blockDim.x - 1) / blockDim.x;
    for (int64_t b = nb - 1; b >= 0; --b) {
        const int64_t c = b * blockDim.x + threadIdx.x;
        const float v = c < n ? __half2float(h[c]) : 0.0f;
        if (count_nonfinite && c < n && !isfinite(v)) atomicAdd(&g_f16_nonfinite, 1ull);
        if (c < n && g_f16_range_on_g) f16_range_note_g(1, v);
        __syncthreads();
        if (c < n) y[c] = v;
        __syncthreads();
    }
}
// BF16 weight rows -> FP16, saturated (bench/results/2026-10-04-rdna2-fp16-prompt: none leaves FP16's range)
__global__ void bf16_to_f16_rows(const uint16_t* __restrict__ s, __half* __restrict__ d, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float f = __uint_as_float((uint32_t) s[i] << 16);
        if (g_f16_range_on_g) f16_range_note_g(0, f);
        d[i] = __float2half(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f));   // as hf_sat: a NaN stays NaN
    }
}
#endif
}  // namespace

void gemm_set_f16_range(bool on) {
#if defined(__HIPCC__)
    const int v = on ? 1 : 0;
    if (cudaMemcpyToSymbol(g_f16_range_on_g, &v, sizeof v) != cudaSuccess) {
        std::fprintf(stderr, "prefill gemm: setting the FP16 range check failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        std::exit(1);
    }
#else
    (void) on;
#endif
}
bool gemm_f16_range_read(float max_abs[2], unsigned long long over[2], bool reset) {
#if defined(__HIPCC__)
    unsigned bits[2] = {0, 0}; unsigned long long o[2] = {0, 0};
    if (cudaMemcpyFromSymbol(bits, g_f16_range_max_g, sizeof bits) != cudaSuccess ||
        cudaMemcpyFromSymbol(o, g_f16_range_over_g, sizeof o) != cudaSuccess) { cudaGetLastError(); return false; }
    for (int k = 0; k < 2; ++k) { union { unsigned u; float f; } c; c.u = bits[k]; max_abs[k] = c.f; over[k] = o[k]; }
    if (reset) {
        const unsigned z[2] = {0, 0}; const unsigned long long zz[2] = {0, 0};
        cudaMemcpyToSymbol(g_f16_range_max_g, z, sizeof z); cudaMemcpyToSymbol(g_f16_range_over_g, zz, sizeof zz);
    }
    return true;
#else
    (void) max_abs; (void) over; (void) reset;
    return false;
#endif
}

namespace {

void ck(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "prefill gemm: %s: cuBLAS status %d\n", what, (int) s);
        std::exit(1);
    }
}

// #247/#325: on Windows (seen on gfx1201), hipBLAS can return success with the correct BF16/FP16 product for some
// shapes (hc up once T >= 96, the router) and still leave hipErrorInvalidValue set, which the next kernel's error
// check turns into an exit. The multiply has finished, so that one stale error is cleared after a GEMM that succeeded;
// any other error still stops the engine. Windows only: on Linux a stale hipErrorInvalidValue is a real error from
// an earlier call and keeps being reported. A no-op everywhere else (CUDA compiles none of it).
#if defined(__HIPCC__) && defined(_WIN32)
void absorb_hipblas_sticky(const char* what) {
    const hipError_t sticky = hipGetLastError();
    if (sticky == hipSuccess || sticky == hipErrorInvalidValue) return;
    std::fprintf(stderr, "prefill gemm: %s left %s\n", what, hipGetErrorString(sticky));
    std::exit(1);
}
#define STRATA_ABSORB_HIPBLAS_STICKY(what) absorb_hipblas_sticky(what)
#else
#define STRATA_ABSORB_HIPBLAS_STICKY(what) ((void) 0)
#endif

// A setup call whose failure the engine survives (the handle keeps its defaults), as before #240 - but said.
void note(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) std::fprintf(stderr, "prefill gemm: %s: cuBLAS status %d (continuing)\n", what, (int) s);
}

#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
struct HipLtCallKey {
    strata::prefill::hipblaslt::InputType type;
    int t;
    int n;
    int k;
    int ldy;
    uint32_t beta_bits;

    bool operator<(const HipLtCallKey& other) const {
        return std::tie(type, n, k, ldy, t, beta_bits) <
               std::tie(other.type, other.n, other.k, other.ldy, other.t, other.beta_bits);
    }
};

struct HipLtCachedAlgo {
    bool supported = false;
    hipblasLtMatmulAlgo_t algo{};
    size_t workspace_bytes = 0;
    // T3 (table health): why a table row did not resolve (the REPORT pass reads it) and whether the heuristic, not a table row, chose the algorithm
    strata::prefill::hipblaslt::RowOutcome reject = strata::prefill::hipblaslt::RowOutcome::Unsupported;
    bool from_heuristic = false;
    bool autotuned = false;   // T5: the algorithm is the startup autotune's (STRATA_HIPBLASLT_AUTOTUNE), not a table row's and not the heuristic's
};

// T5: an algorithm the startup autotune chose for a shape (kept in HipLtState::autotuned, found by the nearest T bucket like a table row)
struct HipLtAutoAlgo {
    hipblasLtMatmulAlgo_t algo{};
    size_t workspace_bytes = 0;
};

struct HipLtDescriptors;
struct HipLtCachedDesc;

// pancake STRATA_HIPBLASLT_DESC_CACHE (opt-in, exact; fork ca2f1eecc, MOD_PLAN.md section 3 item 80): the launch descriptors
// (op + the A/B/C layouts) of one call shape, kept instead of created and destroyed on every hipBLASLt GEMM (four creates,
// two attribute sets and four destroys per call, on the host).  The key is everything the descriptors encode: dtype, T, N,
// K, ldy and the activation stride ldb (max(ldx, K), as HipLtDescriptors::init takes it); beta is a launch scalar, not part
// of a descriptor.  The algorithm still comes from resolve_hipblaslt_algo, unchanged, so a cached set runs the same solution
// with the same descriptor contents as the per-call set it replaces.  Unset: the per-call descriptors, as upstream.
struct HipLtDescKey {
    strata::prefill::hipblaslt::InputType type;
    int t;
    int n;
    int k;
    int ldy;
    int ldb;

    bool operator<(const HipLtDescKey& other) const {
        return std::tie(type, n, k, ldy, ldb, t) < std::tie(other.type, other.n, other.k, other.ldy, other.ldb, other.t);
    }
};

struct HipLtDescEntry {
    std::shared_ptr<HipLtCachedDesc> desc;   // shared: an entry evicted while a launch still holds it stays alive
    uint64_t last_use = 0;
};

// STRATA_HIPBLASLT_DESC_CACHE: unset, empty, 0, off, false or no = off (the per-call descriptors); 1, on, true or yes = on
// with kHipLtDescCacheDefault shapes; N >= 2 = on with at most N shapes (capped at 65536).  Anything else: off, said once.
constexpr size_t kHipLtDescCacheDefault = 256;
size_t hipblaslt_desc_cache_cap() {
    const char* v = std::getenv("STRATA_HIPBLASLT_DESC_CACHE");
    if (v == nullptr || *v == 0) return 0;
    if (std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "no") == 0) return 0;
    if (std::strcmp(v, "on") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "yes") == 0) return kHipLtDescCacheDefault;
    char* end = nullptr;
    const long long n = std::strtoll(v, &end, 10);
    if (end == v || *end != 0 || n < 0) {
        std::fprintf(stderr, "prefill gemm: STRATA_HIPBLASLT_DESC_CACHE=%s is not a number or on/off; the cache stays off\n", v);
        return 0;
    }
    if (n == 1) return kHipLtDescCacheDefault;
    return (size_t) std::min<long long>(n, 1 << 16);
}

// hipBLASLt program T2 (STRATA_HIPBLASLT_NAMEKEY, default off): the library's solution catalog of this build per input type
// (built once, lazily, on the first V3 row of that type) and the outcome counters of the name-keyed resolution.
struct HipLtCatalog {
    bool built = false;
    std::vector<strata::prefill::hipblaslt::AlgoInfo> info;
    uint64_t hash = 0;     // catalog_hash(info): the fingerprint compared with the table's cat_<dtype>
    double build_ms = 0;
};
struct HipLtNameKey {
    std::mutex mu;         // guards the catalog build
    HipLtCatalog bf16, f16;
    uint64_t applied_index = 0, applied_name = 0, applied_alt = 0;
    uint64_t rejected_missing = 0, rejected_ambiguous = 0, rejected_unusable = 0, rejected_moved = 0;
};

struct HipLtState {
    hipblasLtHandle_t handle = nullptr;
    void* workspace = nullptr;
    size_t workspace_bytes = 0;
    strata::prefill::hipblaslt::TuningTable table;
    strata::prefill::hipblaslt::Switches sw;   // T2 / T3 / T4 switches (hipblaslt_policy.hpp), read once at creation
    std::map<HipLtCallKey, HipLtCachedAlgo> cache;
    uint64_t lt_launches = 0;
    uint64_t fallbacks = 0;
    std::set<std::tuple<strata::prefill::hipblaslt::InputType, int, int, int, int>> fallback_shapes;
    // pancake STRATA_HIPBLASLT_DESC_CACHE (0: off).  desc_mu guards the descriptor cache and its counters: a Gemm may be
    // reached from more than one host thread.  The launch itself runs outside it.
    size_t desc_cap = 0;
    std::mutex desc_mu;
    std::map<HipLtDescKey, HipLtDescEntry> desc_cache;
    uint64_t desc_tick = 0, desc_hits = 0, desc_misses = 0, desc_evictions = 0;
    // T3 (STRATA_HIPBLASLT_REPORT, default off): the startup table report, the per-shape census and the exit summary.  census_mu guards the
    // census; nothing here is touched unless REPORT or VERBOSE is on (hipblaslt_census_on()).
    std::mutex census_mu;
    strata::prefill::hipblaslt::Census census;
    strata::prefill::hipblaslt::TableReport table_report;
    bool have_table_report = false;
    std::string table_file;
    int table_version = 0;
    bool exit_summary_done = false;
    HipLtNameKey nk;       // hipBLASLt program T2 (STRATA_HIPBLASLT_NAMEKEY)
    // hipBLASLt program T5 (STRATA_HIPBLASLT_AUTOTUNE, default off): the switches, the autotuned algorithms (filled once at start, read-only after) and
    // the facts the cache file key needs.  at_strict_deferred: STRICT=2 / MIN_APPLIED were held back until the autotune ran.
    strata::prefill::hipblaslt::AutotuneSwitches at_sw;
    strata::prefill::hipblaslt::AutoLookup<HipLtAutoAlgo> autotuned;
    strata::prefill::hipblaslt::AutotuneSummary at_summary;
    bool at_ran = false;
    bool at_strict_deferred = false;
    std::string arch;
    int version = 0;
    std::string table_path;   // the loaded tuning table's path ("" = none): the autotune cache must never overwrite it

    // The exit summary (REPORT or VERBOSE): the table line with the coverage filled in, then one census line per shape.  Called from the
    // destructor and from an atexit hook (a std::exit before the owner is destroyed); kill -9 and SIGTERM still lose it.
    void print_exit_summary() {
        if (exit_summary_done || !(sw.report || std::getenv("STRATA_HIPBLASLT_VERBOSE"))) return;
        exit_summary_done = true;
        std::lock_guard<std::mutex> lk(census_mu);
        if (have_table_report)
            std::fprintf(stderr, "prefill gemm: %s\n",
                         strata::prefill::hipblaslt::report_line(table_file, table_version, table_report, census.coverage()).c_str());
        if (at_ran) std::fprintf(stderr, "prefill gemm: %s\n", strata::prefill::hipblaslt::autotune_summary_line(at_summary).c_str());
        std::fprintf(stderr, "prefill gemm: hipBLASLt census shapes=%zu served=%zu launches=%llu fallbacks=%llu\n", census.shapes(),
                     census.shapes_served(), (unsigned long long) lt_launches, (unsigned long long) fallbacks);
        for (const std::string& line : census.lines()) std::fprintf(stderr, "prefill gemm: hipBLASLt %s\n", line.c_str());
    }

    ~HipLtState();
};

static HipLtState* g_hiplt_live = nullptr;   // T3: the state the atexit summary hook reads; cleared by the destructor

HipLtState::~HipLtState() {
    {
        print_exit_summary();
        if (g_hiplt_live == this) g_hiplt_live = nullptr;
        if (std::getenv("STRATA_HIPBLASLT_VERBOSE")) {
            std::fprintf(stderr, "prefill gemm: hipBLASLt summary launches=%llu fallbacks=%llu unique_fallback_shapes=%zu\n",
                         (unsigned long long) lt_launches, (unsigned long long) fallbacks, fallback_shapes.size());
            if (sw.namekey)
                std::fprintf(stderr,
                             "prefill gemm: hipBLASLt namekey applied_index=%llu applied_name=%llu applied_alt=%llu rejected_missing=%llu "
                             "rejected_ambiguous=%llu rejected_unusable=%llu rejected_moved=%llu (per distinct call shape)\n",
                             (unsigned long long) nk.applied_index, (unsigned long long) nk.applied_name,
                             (unsigned long long) nk.applied_alt, (unsigned long long) nk.rejected_missing,
                             (unsigned long long) nk.rejected_ambiguous, (unsigned long long) nk.rejected_unusable,
                             (unsigned long long) nk.rejected_moved);
            if (desc_cap > 0)
                std::fprintf(stderr,
                             "prefill gemm: hipBLASLt descriptor cache cap=%zu shapes=%zu hits=%llu misses=%llu evictions=%llu\n",
                             desc_cap, desc_cache.size(), (unsigned long long) desc_hits, (unsigned long long) desc_misses,
                             (unsigned long long) desc_evictions);
            for (const auto& shape : fallback_shapes) {
                const auto type = std::get<0>(shape);
                std::fprintf(stderr, "prefill gemm: fallback shape dtype=%s T=%d N=%d K=%d ldy=%d\n",
                             type == strata::prefill::hipblaslt::InputType::bf16 ? "bf16" : "f16",
                             std::get<1>(shape), std::get<2>(shape), std::get<3>(shape), std::get<4>(shape));
            }
        }
        desc_cache.clear();   // (pancake) the cached descriptors go before the handle
        if (handle) hipblasLtDestroy(handle);
    }
}

// T3: true when REPORT or VERBOSE is set: the census is kept only then (zero cost otherwise).
static bool hipblaslt_census_on() {
    static const bool v = [] {
        const char* r = std::getenv("STRATA_HIPBLASLT_REPORT");
        return std::getenv("STRATA_HIPBLASLT_VERBOSE") != nullptr || strata::prefill::hipblaslt::switch_on(r);
    }();
    return v;
}
static void hipblaslt_census_note(HipLtState& st, strata::prefill::hipblaslt::InputType type, int t, int n, int k, int ldy,
                                  strata::prefill::hipblaslt::Served by) {
    if (!hipblaslt_census_on()) return;
    std::lock_guard<std::mutex> lk(st.census_mu);
    st.census.record(type, n, k, ldy, t, by);
}

// LEADS.md Part T T2 / T4 (opt-in, default off): STRATA_HIPBLASLT_WARN_MISSING=1 says on stderr, once, every way the hipBLASLt tuning table
// is silently not used (no file for this hipBLASLt version, off, wrong card) and the first 32 GEMM shapes that fall back to hipBLASEx.  A
// build that moves to another ROCm (hipBLASLt 1.5.0 = 100500 on ROCm 10.2) otherwise loses up to 28% of the prompt rate without a line (T-096).
// Unset: nothing is printed and nothing changes.
static bool hipblaslt_warn_missing_on() {
    static const bool v = [] { const char* e = std::getenv("STRATA_HIPBLASLT_WARN_MISSING"); return e != nullptr && e[0] != '\0' && e[0] != '0'; }();
    return v;
}
static void hipblaslt_warn_missing(const std::string& why) {
    if (hipblaslt_warn_missing_on())
        std::fprintf(stderr, "prefill gemm: STRATA_HIPBLASLT_WARN_MISSING: no tuning table in use: %s (prompt GEMMs run on hipBLASEx)\n", why.c_str());
}
static void hipblaslt_note_fallback(HipLtState& st, strata::prefill::hipblaslt::InputType type, int t, int n, int k, int ldy) {
    const bool fresh = st.fallback_shapes.emplace(type, t, n, k, ldy).second;
    if (fresh && hipblaslt_warn_missing_on() && st.fallback_shapes.size() <= 32)
        std::fprintf(stderr, "prefill gemm: STRATA_HIPBLASLT_WARN_MISSING: hipBLASEx fallback shape dtype=%s T=%d N=%d K=%d ldy=%d (%zu so far)\n",
                     type == strata::prefill::hipblaslt::InputType::bf16 ? "bf16" : "f16", t, n, k, ldy, st.fallback_shapes.size());
}

// LEADS.md Part T T3 (opt-in, default off, LOSSY-POSSIBLE): STRATA_HIPBLASLT_HEURISTIC=1.  Where no tuning table row serves a prompt GEMM (no table
// loaded for this hipBLASLt version, or the shape is not in it) the call asks hipBLASLt's own heuristic (ROCm 10.2: the Origami retune of the gfx1100
// fp16 / bf16 NN GEMMs) for its first algorithm instead of falling back to hipBLASEx.  Rows the table has keep their solution.  A heuristic
// algorithm can differ from hipBLASEx and from the table's solution in the last bit: the quality gate decides, exactness is NOT assumed.
static bool hipblaslt_heuristic_on() {
    static const bool v = [] { const char* e = std::getenv("STRATA_HIPBLASLT_HEURISTIC"); return e != nullptr && e[0] != '\0' && e[0] != '0'; }();
    return v;
}

struct HipLtDescriptors {
    hipblasLtMatmulDesc_t op = nullptr;
    hipblasLtMatrixLayout_t a = nullptr;
    hipblasLtMatrixLayout_t b = nullptr;
    hipblasLtMatrixLayout_t c = nullptr;

    ~HipLtDescriptors() {
        if (op) hipblasLtMatmulDescDestroy(op);
        if (a) hipblasLtMatrixLayoutDestroy(a);
        if (b) hipblasLtMatrixLayoutDestroy(b);
        if (c) hipblasLtMatrixLayoutDestroy(c);
    }

    bool init(hipDataType type, int t, int n, int k, int ldy, int ldb = 0) {
        const hipblasOperation_t trans_a = HIPBLAS_OP_T;
        const hipblasOperation_t trans_b = HIPBLAS_OP_N;
        if (hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)) !=
                HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)) !=
                HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&a, type, k, n, k) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&b, type, k, t, ldb > k ? ldb : k) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&c, HIP_R_32F, n, t, ldy) != HIPBLAS_STATUS_SUCCESS) {
            return false;
        }
        return true;
    }
};

// pancake STRATA_HIPBLASLT_DESC_CACHE: one cached descriptor set, shared by the calls of its shape
struct HipLtCachedDesc {
    HipLtDescriptors d;
    std::mutex launch_mu;   // a cached set is shared: one hipblasLtMatmul at a time on it (uncontended in practice)
};

// The cached set for this call shape (made on first use), or nullptr when hipBLASLt refuses to create it (not cached:
// the next call tries again and falls back the same way).  `ldx` as try_hipblaslt casts it for the per-call set.
std::shared_ptr<HipLtCachedDesc> hipblaslt_cached_descriptors(HipLtState& state, strata::prefill::hipblaslt::InputType type,
                                                              int t, int n, int k, int ldy, int ldx) {
    const hipDataType input_type = type == strata::prefill::hipblaslt::InputType::bf16 ? HIP_R_16BF : HIP_R_16F;
    const int ldb = ldx > k ? ldx : k;   // what init does with its ldb: the key holds the stride the layout gets
    const HipLtDescKey key{type, t, n, k, ldy, ldb};
    std::lock_guard<std::mutex> lock(state.desc_mu);
    const uint64_t now = ++state.desc_tick;
    if (const auto it = state.desc_cache.find(key); it != state.desc_cache.end()) {
        it->second.last_use = now;
        ++state.desc_hits;
        return it->second.desc;
    }
    ++state.desc_misses;
    auto d = std::make_shared<HipLtCachedDesc>();
    if (!d->d.init(input_type, t, n, k, ldy, ldb)) return nullptr;
    if (state.desc_cache.size() >= state.desc_cap) {   // bounded: drop the least recently used shape (a scan, misses only)
        auto victim = state.desc_cache.begin();
        for (auto it = state.desc_cache.begin(); it != state.desc_cache.end(); ++it)
            if (it->second.last_use < victim->second.last_use) victim = it;
        state.desc_cache.erase(victim);
        ++state.desc_evictions;
    }
    state.desc_cache.emplace(key, HipLtDescEntry{d, now});
    return d;
}

// The engine package's own tuning folder (<engine folder>/tuning), for a start that did not come through the launcher (a hand-made
// config, a CLI run): without a table the prompt GEMMs fall back to plain hipBLAS and a Strix Halo reads prompts at half speed
// (340 against 690 tok/s, IQ3_S 4K).  The launcher sets STRATA_HIPBLASLT_TUNING itself; this is the same table found by the engine.
std::string own_tuning_dir() {
#if defined(_WIN32)
    char p[4096] = {};
    const DWORD n = GetModuleFileNameA(nullptr, p, (DWORD) sizeof(p));
    std::string s(p, n);
    const size_t k = s.find_last_of("\\/");
    return k == std::string::npos ? std::string() : s.substr(0, k + 1) + "tuning/";
#else
    char p[4096] = {};
    const ssize_t n = readlink("/proc/self/exe", p, sizeof(p) - 1);
    std::string s(p, n > 0 ? (size_t) n : 0);
    const size_t k = s.find_last_of('/');
    return k == std::string::npos ? std::string() : s.substr(0, k + 1) + "tuning/";
#endif
}

HipLtCachedAlgo resolve_hipblaslt_algo(HipLtState& state, strata::prefill::hipblaslt::InputType type, int t,
                                       int n, int k, int ldy, float beta);
HipLtCachedAlgo resolve_hipblaslt_algo_base(HipLtState& state, strata::prefill::hipblaslt::InputType type, int t,
                                            int n, int k, int ldy, float beta);

// No usable table: without STRATA_HIPBLASLT_HEURISTIC the prompt GEMMs run on hipBLASEx (nullptr, as always); with it the state is kept and
// every shape asks the heuristic (resolve_hipblaslt_algo).
// T3: STRATA_HIPBLASLT_REPORT=1 says so in a line that cannot satisfy the "rejected=0" proof pattern; STRATA_HIPBLASLT_TABLE_STRICT=2 refuses to start.
static void hipblaslt_register_live(HipLtState* st);
static std::unique_ptr<HipLtState> hipblaslt_no_table(std::unique_ptr<HipLtState> st, const std::string& why) {
    hipblaslt_warn_missing(why);
    if (st->sw.report) std::fprintf(stderr, "prefill gemm: hipBLASLt table: none (%s)\n", why.c_str());
    if (st->sw.strict2) {
        std::fprintf(stderr, "prefill gemm: STRATA_HIPBLASLT_TABLE_STRICT=2: no usable hipBLASLt tuning table (%s); refusing to start.\n", why.c_str());
        std::exit(1);
    }
    if (!hipblaslt_heuristic_on() && !st->at_sw.on) return nullptr;
    hipblaslt_register_live(st.get());
    if (hipblaslt_heuristic_on())
        std::fprintf(stderr, "prefill gemm: STRATA_HIPBLASLT_HEURISTIC: no tuning table (%s): every prompt GEMM asks the hipBLASLt heuristic for its "
                             "algorithm (the last bit may differ from hipBLASEx; the quality gate decides)\n", why.c_str());
    if (st->at_sw.on)
        std::fprintf(stderr, "prefill gemm: STRATA_HIPBLASLT_AUTOTUNE: no tuning table (%s): the built-in shape list is timed at start, the rest stays on %s\n",
                     why.c_str(), hipblaslt_heuristic_on() ? "the heuristic" : "hipBLASEx");
    st->desc_cap = hipblaslt_desc_cache_cap();
    return st;
}

static HipLtCachedAlgo hipblaslt_heuristic_algo(HipLtState& state, strata::prefill::hipblaslt::InputType type, int t, int n, int k, int ldy,
                                                float beta) {
    HipLtCachedAlgo r;
    HipLtDescriptors desc;
    const hipDataType input_type = type == strata::prefill::hipblaslt::InputType::bf16 ? HIP_R_16BF : HIP_R_16F;
    if (!desc.init(input_type, t, n, k, ldy)) return r;
    hipblasLtMatmulPreference_t pref = nullptr;
    if (hipblasLtMatmulPreferenceCreate(&pref) != HIPBLAS_STATUS_SUCCESS) return r;
    const uint64_t max_ws = state.workspace_bytes;
    (void) hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));
    // STRATA_HIPBLASLT_HEURISTIC_COUNT (default 1 = the library's first answer): ask for the top N and take the first the library accepts
    const int want = std::max(1, std::min(state.sw.heuristic_count, 32));
    hipblasLtMatmulHeuristicResult_t res[32];
    int found = 0;
    const hipblasStatus_t st = hipblasLtMatmulAlgoGetHeuristic(state.handle, desc.op, desc.a, desc.b, desc.c, desc.c, pref, want, res, &found);
    (void) hipblasLtMatmulPreferenceDestroy(pref);
    if (st != HIPBLAS_STATUS_SUCCESS || found < 1) return r;
    const float alpha = 1.0f;
    int pick = -1;
    size_t required_workspace = 0;
    for (int i = 0; i < found && pick < 0; ++i) {
        if (res[i].state != HIPBLAS_STATUS_SUCCESS) continue;
        required_workspace = res[i].workspaceSize;
        if (hipblaslt_ext::matmulIsAlgoSupported(state.handle, desc.op, &alpha, desc.a, desc.b, &beta, desc.c, desc.c, res[i].algo,
                                                 required_workspace) == HIPBLAS_STATUS_SUCCESS)
            pick = i;
    }
    if (pick < 0) return r;
    r.supported = true;
    r.from_heuristic = true;
    r.algo = res[pick].algo;
    r.workspace_bytes = required_workspace;
    static std::atomic<int> logged{0};
    if (logged.fetch_add(1) < 8)
        std::fprintf(stderr, "prefill gemm: STRATA_HIPBLASLT_HEURISTIC: dtype=%s T=%d N=%d K=%d ldy=%d -> solution %d, workspace %zu\n",
                     type == strata::prefill::hipblaslt::InputType::bf16 ? "bf16" : "f16", t, n, k, ldy,
                     hipblaslt_ext::getIndexFromAlgo(res[pick].algo), required_workspace);
    return r;
}

std::unique_ptr<HipLtState> create_hipblaslt_state(void* workspace, size_t workspace_bytes) {
    namespace hl = strata::prefill::hipblaslt;
    // (the eight names are read with literal getenv calls so the settings register scan sees them)
    const hl::Switches sw = hl::Switches::from_env([](const char* n) -> const char* {
        if (std::strcmp(n, "STRATA_HIPBLASLT_TABLE_STRICT") == 0) return std::getenv("STRATA_HIPBLASLT_TABLE_STRICT");
        if (std::strcmp(n, "STRATA_HIPBLASLT_TABLE_NEAREST") == 0) return std::getenv("STRATA_HIPBLASLT_TABLE_NEAREST");
        if (std::strcmp(n, "STRATA_HIPBLASLT_HEURISTIC") == 0) return std::getenv("STRATA_HIPBLASLT_HEURISTIC");
        if (std::strcmp(n, "STRATA_HIPBLASLT_HEURISTIC_COUNT") == 0) return std::getenv("STRATA_HIPBLASLT_HEURISTIC_COUNT");
        if (std::strcmp(n, "STRATA_HIPBLASLT_WARMUP") == 0) return std::getenv("STRATA_HIPBLASLT_WARMUP");
        if (std::strcmp(n, "STRATA_HIPBLASLT_WARMUP_MAX_MIB") == 0) return std::getenv("STRATA_HIPBLASLT_WARMUP_MAX_MIB");
        if (std::strcmp(n, "STRATA_HIPBLASLT_REPORT") == 0) return std::getenv("STRATA_HIPBLASLT_REPORT");
        if (std::strcmp(n, "STRATA_HIPBLASLT_TABLE_MIN_APPLIED") == 0) return std::getenv("STRATA_HIPBLASLT_TABLE_MIN_APPLIED");
        if (std::strcmp(n, "STRATA_HIPBLASLT_NAMEKEY") == 0) return std::getenv("STRATA_HIPBLASLT_NAMEKEY");
        return nullptr;
    });
    if (!sw.note.empty()) std::fprintf(stderr, "prefill gemm: %s\n", sw.note.c_str());
    // T5 (the names are read with literal getenv calls so the settings register scan sees them)
    const hl::AutotuneSwitches at_sw = hl::AutotuneSwitches::from_env([](const char* n) -> const char* {
        if (std::strcmp(n, "STRATA_HIPBLASLT_AUTOTUNE") == 0) return std::getenv("STRATA_HIPBLASLT_AUTOTUNE");
        if (std::strcmp(n, "STRATA_HIPBLASLT_AUTOTUNE_N") == 0) return std::getenv("STRATA_HIPBLASLT_AUTOTUNE_N");
        if (std::strcmp(n, "STRATA_HIPBLASLT_AUTOTUNE_BUDGET_S") == 0) return std::getenv("STRATA_HIPBLASLT_AUTOTUNE_BUDGET_S");
        if (std::strcmp(n, "STRATA_HIPBLASLT_AUTOTUNE_MAX_MIB") == 0) return std::getenv("STRATA_HIPBLASLT_AUTOTUNE_MAX_MIB");
        if (std::strcmp(n, "STRATA_HIPBLASLT_AUTOTUNE_MARGIN_PCT") == 0) return std::getenv("STRATA_HIPBLASLT_AUTOTUNE_MARGIN_PCT");
        if (std::strcmp(n, "STRATA_HIPBLASLT_AUTOTUNE_SHAPES") == 0) return std::getenv("STRATA_HIPBLASLT_AUTOTUNE_SHAPES");
        if (std::strcmp(n, "STRATA_HIPBLASLT_AUTOTUNE_SPLITK") == 0) return std::getenv("STRATA_HIPBLASLT_AUTOTUNE_SPLITK");
        if (std::strcmp(n, "STRATA_HIPBLASLT_AUTOTUNE_CACHE") == 0) return std::getenv("STRATA_HIPBLASLT_AUTOTUNE_CACHE");
        return nullptr;
    });
    if (!at_sw.note.empty()) std::fprintf(stderr, "prefill gemm: %s\n", at_sw.note.c_str());
    std::string path_own;
    const char* path = std::getenv("STRATA_HIPBLASLT_TUNING");
    bool from_package = false, table_forced = false, table_off = false;
    if (!path || !*path) {
        const char* tsw = std::getenv("STRATA_HIPBLASLT_TABLE");     // the launcher's switch (strata_control/hipblaslt_tuning.py): off / on / auto
        std::string low = tsw != nullptr ? tsw : "";                   // trimmed and lower case, as the launcher reads it
        while (!low.empty() && std::isspace((unsigned char) low.back())) low.pop_back();
        while (!low.empty() && std::isspace((unsigned char) low.front())) low.erase(low.begin());
        for (char& ch : low) ch = (char) std::tolower((unsigned char) ch);
        const auto word = [&](std::initializer_list<const char*> ws) {
            for (const char* w : ws) if (low == w) return true;
            return false;
        };
        if (word({"off", "0", "no", "false", "none", "disable", "disabled"})) {   // never the packaged table
            hipblaslt_warn_missing("STRATA_HIPBLASLT_TABLE is off");
            if (!at_sw.on) return nullptr;
            table_off = true;   // T5: no table by request, but the autotune still times the built-in shape list (state kept below)
        }
        table_forced = word({"on", "1", "yes", "true", "force", "enable", "enabled"});          // any card that has a table beside the engine
        from_package = true;                                          // the file is found below, once the card and the version are known
    }

    auto state = std::make_unique<HipLtState>();
    state->sw = sw;
    state->at_sw = at_sw;
    state->workspace = workspace;
    // ROCm 10.2.0 Known Issue: hipBLASLt 1.5.0 workspace sizes > UINT32_MAX trigger 32-bit internal overflow / UB.
    state->workspace_bytes = std::min<size_t>(workspace_bytes, static_cast<size_t>(UINT32_MAX));
    if (hipblasLtCreate(&state->handle) != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "prefill gemm: hipBLASLt handle creation failed; using hipBLASEx\n");
        return nullptr;
    }

    int version = 0;
    if (hipblasLtGetVersion(state->handle, &version) != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "prefill gemm: hipBLASLt version query failed; using hipBLASEx\n");
        return nullptr;
    }
    int device = 0;
    hipDeviceProp_t properties{};
    if (hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties(&properties, device) != hipSuccess) {
        std::fprintf(stderr, "prefill gemm: HIP device query failed; using hipBLASEx\n");
        return nullptr;
    }
    std::string arch(properties.gcnArchName);
    const auto suffix = arch.find(':');
    if (suffix != std::string::npos) arch.resize(suffix);

    // T2: every way of ending up without a table is said, with the key looked for and the keys found; STRICT refuses to start.
    const std::string key = hl::table_key(arch, version);
    const auto table_stop = [&](const std::string& message, const char* status) {
        std::fprintf(stderr, "prefill gemm: %s\n", message.c_str());
        std::fprintf(stderr, "prefill gemm: hipBLASLt table status=%s key=%s heuristic=%d strict=%d\n", status, key.c_str(),
                     hipblaslt_heuristic_on() ? 1 : 0, sw.strict ? 1 : 0);
        if (sw.strict) std::exit(1);
    };
    int load_version = version;
    state->arch = arch;
    state->version = version;
    if (table_off) return hipblaslt_no_table(std::move(state), "STRATA_HIPBLASLT_TABLE is off");

    bool cwsr_safe = true;
#if defined(__linux__)
    if (arch == "gfx1103") {
        auto read_small = [](const char* file) -> std::string {
            std::ifstream in(file);
            if (!in) return {};
            std::ostringstream os;
            os << in.rdbuf();
            return os.str();
        };
        const int cwsr_val = strata::prefill::hipblaslt::parse_cwsr_enable_value(
            read_small("/sys/module/amdgpu/parameters/cwsr_enable"));
        const bool cmd_off = strata::prefill::hipblaslt::cmdline_has_cwsr_disabled(read_small("/proc/cmdline"));
        cwsr_safe = strata::prefill::hipblaslt::gfx1103_hipblaslt_cwsr_safe(arch, true, cwsr_val, cmd_off);
    }
#endif

    if (from_package) {
        // Unset or "auto": gfx11 matrix-core parts (RX 7000 discrete RDNA3 + Strix Halo / 780M / 890M gfx1150) take a matching
        // packaged tuning table automatically unless STRATA_GFX11_DEFAULTS=0 (on RX 7900 XTX, 128K prompt +82%: 926 -> 1,687 tok/s);
        // gfx12 parts keep the opt-in STRATA_HIPBLASLT_TABLE=on rule.
        const char* off11 = std::getenv("STRATA_GFX11_DEFAULTS");
        const bool g11_auto = !(off11 != nullptr && off11[0] == '0') && strata::kernels::gfx_arch_is_gfx11_wmma(arch.c_str());
        if (!table_forced && arch != "gfx1151" && !g11_auto) {
            return hipblaslt_no_table(std::move(state), arch + " takes no packaged table by default (STRATA_HIPBLASLT_TABLE=on forces one)");
        }
        if (!table_forced && !cwsr_safe) {
            std::fprintf(stderr, "prefill gemm: gfx1103 hipBLASLt tuning table skipped because amdgpu.cwsr_enable is not 0 "
                                 "(#6132/#6574); add amdgpu.cwsr_enable=0 to kernel cmdline or set STRATA_HIPBLASLT_TABLE=on "
                                 "to force; using hipBLASEx\n");
            return nullptr;
        }
        const std::string dir = own_tuning_dir();
        if (dir.empty()) {
            return hipblaslt_no_table(std::move(state), "the engine's own tuning folder cannot be found");
        }
        path_own = dir + arch + "-hipblaslt-" + std::to_string(version) + ".txt";
        std::FILE* f = std::fopen(path_own.c_str(), "rb");
        if (f != nullptr) {
            std::fclose(f);
        } else {
            // ROCm 10.2+ (hipBLASLt >= 100500): allow a V2 kernel-name table calibrated on >= 100500 when no exact version file exists.
            path_own.clear();
            int best_v = -1;
            const std::string prefix = arch + "-hipblaslt-";
            std::error_code ec;
            if (version >= 100500) {
                for (const auto& ent : std::filesystem::directory_iterator(dir, ec)) {
                    if (!ent.is_regular_file(ec)) continue;
                    const std::string nm = ent.path().filename().string();
                    if (nm.rfind(prefix, 0) != 0 || nm.size() <= prefix.size() + 4 || nm.substr(nm.size() - 4) != ".txt") continue;
                    const int fv = std::atoi(nm.c_str() + prefix.size());
                    if (fv < 100500 || fv <= best_v) continue;
                    strata::prefill::hipblaslt::TuningTable probe;
                    std::string perr;
                    if (probe.load(ent.path().string(), arch, version, perr, sw.namekey) &&
                        (probe.format_version() == 2 || (sw.namekey && probe.format_version() == 3))) {
                        best_v = fv;
                        path_own = ent.path().string();
                    }
                }
            }
            if (path_own.empty()) {
                // T2 (STRATA_HIPBLASLT_TABLE_NEAREST / _STRICT, LEADS.md Part T): no file of this card and version; the older table when NEAREST=1, else loud
                const auto plan = hl::plan_table(hl::list_table_names(dir), arch, version, sw);
                if (plan.match == hl::TableMatch::Nearest) {
                    std::fprintf(stderr, "prefill gemm: %s\n", plan.message.c_str());
                    path_own = dir + plan.file;
                    load_version = plan.version;
                } else {
                    table_stop(plan.message, "missing");
                    return hipblaslt_no_table(std::move(state), "no file " + dir + arch + "-hipblaslt-" + std::to_string(version) + ".txt for this hipBLASLt version " +
                                                                    std::to_string(version) + " (set STRATA_HIPBLASLT_TUNING to a table tuned on it)");
                }
            }
        }
        path = path_own.c_str();
    }
    if (!cwsr_safe) {
        std::fprintf(stderr, "prefill gemm: WARNING: loading hipBLASLt tuning table on gfx1103 while amdgpu.cwsr_enable is not 0 "
                             "(#6132/#6574); if warm-up resets the GPU, add amdgpu.cwsr_enable=0 to kernel cmdline\n");
    }
    std::string error;
    if (!state->table.load(path, arch, load_version, error, sw.namekey)) {
        std::string folder(path);
        const size_t slash = folder.find_last_of("\\/");
        folder = slash == std::string::npos ? std::string(".") : folder.substr(0, slash);
        const auto found = hl::plan_table(hl::list_table_names(folder), arch, version, hl::Switches{}).found_keys;
        table_stop(hl::no_table_message(arch, version, found, sw, error + ", file " + path, true), "failed");
        std::fprintf(stderr, "prefill gemm: %s; using hipBLASEx\n", error.c_str());
        return hipblaslt_no_table(std::move(state), error);
    }
    state->table_path = path;
    std::fprintf(stderr, "prefill gemm: hipBLASLt table status=%s key=%s\n", load_version == version ? "exact" : "nearest", key.c_str());
    std::fprintf(stderr, "prefill gemm: hipBLASLt tuning enabled (%zu rows, %s, version %d)\n",
                 state->table.rows().size(), arch.c_str(), version);
    if (state->table.format_version() == 3)
        std::fprintf(stderr, "prefill gemm: hipBLASLt V3 table (rows keyed by solution-name hash): %s\n",
                     sw.namekey ? "STRATA_HIPBLASLT_NAMEKEY=1: rows are resolved by name when the index no longer names the tuned solution"
                                : "STRATA_HIPBLASLT_NAMEKEY is off: every row acts as its plain solution-index row, no name check");
    // LEADS.md Part T T4 (opt-in STRATA_HIPBLASLT_WARM=1, default off): hipBLASLt 1.5.0 (ROCm 10.2) keeps its solution catalogs compressed and unpacks
    // them on first use, so the first prompt after a start can pay for it.  Resolve every table row once here (the same lookup a prompt GEMM does,
    // no kernel is launched, the table and the chosen solutions are unchanged), and say how long it took.
    if (const char* wm = std::getenv("STRATA_HIPBLASLT_WARM"); wm != nullptr && wm[0] != '\0' && wm[0] != '0') {
        const auto t0 = std::chrono::steady_clock::now();
        size_t resolved_rows = 0;
        for (const auto& row : state->table.rows())
            if (resolve_hipblaslt_algo(*state, row.type, row.t_bucket, row.n, row.k, row.ldy, 0.0f).supported) ++resolved_rows;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "prefill gemm: STRATA_HIPBLASLT_WARM: %zu of %zu table rows resolved in %.1f ms\n", resolved_rows,
                     state->table.rows().size(), ms);
    }
    // T3 (STRATA_HIPBLASLT_REPORT=1, default off; exactness E0: nothing chosen or launched changes): resolve every table row once with its own T (the
    // lookup a prompt GEMM does; the algorithm cache is filled as WARM does, so this pass includes the WARM cost: the catalog unpack), print ONE line, and
    // with STRATA_HIPBLASLT_TABLE_STRICT=2 / STRATA_HIPBLASLT_TABLE_MIN_APPLIED refuse to start when rows were rejected.
    if (sw.report) {
        struct LtRowResolver final : hl::RowResolver {
            HipLtState& st;
            explicit LtRowResolver(HipLtState& s) : st(s) {}
            hl::RowVerdict resolve(const hl::TuningRow& row) override {
                const HipLtCachedAlgo r = resolve_hipblaslt_algo(st, row.type, row.t_bucket, row.n, row.k, row.ldy, 0.0f);
                hl::RowVerdict v;
                if (r.supported && !r.from_heuristic && !r.autotuned) {   // from_heuristic: the row's own algorithm was refused and the heuristic stood in
                    v.outcome = hl::RowOutcome::Applied;
                    v.workspace_bytes = r.workspace_bytes;
                } else {
                    v.outcome = r.supported ? hl::RowOutcome::Unsupported : r.reject;
                }
                return v;
            }
        } resolver(*state);
        const auto t0 = std::chrono::steady_clock::now();
        state->table_report = hl::build_report(state->table.rows(), resolver, (uint64_t) state->workspace_bytes);
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        state->have_table_report = true;
        state->table_version = load_version;
        {
            const std::string p(path);
            const size_t sl = p.find_last_of("\\/");
            state->table_file = sl == std::string::npos ? p : p.substr(sl + 1);
        }
        std::fprintf(stderr, "prefill gemm: %s resolve_s=%.2f\n",
                     hl::report_line(state->table_file, state->table_version, state->table_report, "pending").c_str(), secs);
        const hl::StrictVerdict sv = hl::decide_strict(sw, state->table_report);
        if (sv.stop && state->at_sw.on) {
            state->at_strict_deferred = true;   // T5: the autotune (hipblaslt_autotune_at_init) may cover the rejected rows; it decides after its pass
        } else if (sv.stop) {
            std::fprintf(stderr, "prefill gemm: %s\n", sv.message.c_str());
            std::exit(1);
        }
    }
    state->desc_cap = hipblaslt_desc_cache_cap();   // pancake STRATA_HIPBLASLT_DESC_CACHE (unset: 0, off)
    if (state->desc_cap > 0)
        std::fprintf(stderr, "prefill gemm: hipBLASLt descriptor cache on, at most %zu shapes (STRATA_HIPBLASLT_DESC_CACHE)\n",
                     state->desc_cap);
    hipblaslt_register_live(state.get());
    return state;
}

// hipBLASLt program T2 (STRATA_HIPBLASLT_NAMEKEY=1, default off): the solution catalog of this build for one input type (TN, f32 C/D,
// compute f32: the layout of every prompt GEMM), built on first use.  Index, solution-name hash and kernel-name hash per entry.
static const HipLtCatalog& hipblaslt_catalog(HipLtState& st, strata::prefill::hipblaslt::InputType type) {
    namespace hl = strata::prefill::hipblaslt;
    std::lock_guard<std::mutex> lock(st.nk.mu);
    HipLtCatalog& c = type == hl::InputType::bf16 ? st.nk.bf16 : st.nk.f16;
    if (c.built) return c;
    c.built = true;
    const auto t0 = std::chrono::steady_clock::now();
    const hipDataType it = type == hl::InputType::bf16 ? HIP_R_16BF : HIP_R_16F;
    std::vector<hipblasLtMatmulHeuristicResult_t> all;
    const hipblasStatus_t status = hipblaslt_ext::getAllAlgos(st.handle, hipblaslt_ext::GemmType::HIPBLASLT_GEMM, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                                              it, it, HIP_R_32F, HIP_R_32F, HIPBLAS_COMPUTE_32F, all);
    if (status == HIPBLAS_STATUS_SUCCESS) {
        c.info.reserve(all.size());
        for (auto& r : all) {
            hl::AlgoInfo a;
            a.index = hipblaslt_ext::getIndexFromAlgo(r.algo);
            a.sol_name = hipblaslt_ext::getSolutionNameFromAlgo(st.handle, r.algo);
            a.sol_hash = hl::fnv1a64(a.sol_name);
            a.kern_hash = hl::fnv1a64(hipblaslt_ext::getKernelNameFromAlgo(st.handle, r.algo));
            c.info.push_back(std::move(a));
        }
    }
    c.hash = hl::catalog_hash(c.info);
    c.build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const uint64_t want = st.table.catalog_fingerprint(type);
    std::fprintf(stderr, "prefill gemm: STRATA_HIPBLASLT_NAMEKEY: catalog dtype=%s status=%d algos=%zu fingerprint=%s table=%s (%s) built in %.1f ms\n",
                 type == hl::InputType::bf16 ? "bf16" : "f16", (int) status, c.info.size(), hl::hash16(c.hash).c_str(),
                 hl::hash16(want).c_str(), want == c.hash ? "same build catalog, the index is valid" : "different catalog, rows resolve by name",
                 c.build_ms);
    return c;
}

// The V3 row of a call, resolved against this build's catalog (hipblaslt_names.hpp resolve_by_name).  Returns the same HipLtCachedAlgo the
// index path would: the algorithm comes from getAlgosFromIndex of the chosen catalog index (round trip checked) and has passed
// matmulIsAlgoSupported at the actual problem with a required workspace within the engine's.  Every outcome other than "the tuned index,
// verified by hash" is said on stderr (once per call shape) and counted.
static HipLtCachedAlgo hipblaslt_namekey_algo(HipLtState& state, const strata::prefill::hipblaslt::TuningRow& row,
                                              strata::prefill::hipblaslt::InputType type, int t, int n, int k, int ldy, float beta,
                                              HipLtDescriptors& desc) {
    namespace hl = strata::prefill::hipblaslt;
    HipLtCachedAlgo resolved;
    const bool verbose = std::getenv("STRATA_HIPBLASLT_VERBOSE") != nullptr;
    const char* dt = type == hl::InputType::bf16 ? "bf16" : "f16";
    const HipLtCatalog& cat = hipblaslt_catalog(state, type);
    const float alpha = 1.0f;
    hipblasLtMatmulAlgo_t chosen{};
    size_t chosen_ws = 0;
    const auto usable = [&](const hl::AlgoInfo& a, std::string& why) {
        std::vector<int> ids{a.index};
        std::vector<hipblasLtMatmulHeuristicResult_t> cand;
        if (hipblaslt_ext::getAlgosFromIndex(state.handle, ids, cand) != HIPBLAS_STATUS_SUCCESS || cand.empty() ||
            cand.front().state != HIPBLAS_STATUS_SUCCESS || hipblaslt_ext::getIndexFromAlgo(cand.front().algo) != a.index) {
            why = "index " + std::to_string(a.index) + " cannot be loaded";
            return false;
        }
        auto algo = cand.front().algo;
        if (hl::fnv1a64(hipblaslt_ext::getSolutionNameFromAlgo(state.handle, algo)) != a.sol_hash) {
            why = "index " + std::to_string(a.index) + " loads another solution than the catalog lists";
            return false;
        }
        size_t req = 0;
        if (hipblaslt_ext::matmulIsAlgoSupported(state.handle, desc.op, &alpha, desc.a, desc.b, &beta, desc.c, desc.c, algo, req) !=
            HIPBLAS_STATUS_SUCCESS) {
            why = "index " + std::to_string(a.index) + " rejects actual T=" + std::to_string(t) + " N=" + std::to_string(n) + " K=" + std::to_string(k) + " ldy=" + std::to_string(ldy);
            return false;
        }
        if (req > state.workspace_bytes) {
            why = "needs workspace " + std::to_string(req) + " > engine workspace " + std::to_string(state.workspace_bytes);
            return false;
        }
        chosen = algo;
        chosen_ws = req;
        return true;
    };
    hl::NameKeyRow nr;
    nr.solution_id = row.solution_id;
    nr.sol_hash = row.sol_hash;
    nr.kern_hash = row.kern_hash;
    nr.alt[0] = row.alt[0];
    nr.alt[1] = row.alt[1];
    const hl::NameResolution res = hl::resolve_by_name(nr, cat.info, state.table.catalog_fingerprint(type), usable);
    if (res.kind == hl::ResolveKind::Missing) {
        ++state.nk.rejected_missing;
        if (res.ambiguous) ++state.nk.rejected_ambiguous;
        if (res.unusable) ++state.nk.rejected_unusable;
        if (res.index_moved) ++state.nk.rejected_moved;
        std::fprintf(stderr,
                     "prefill gemm: STRATA_HIPBLASLT_NAMEKEY: rejected by name dtype=%s T=%d N=%d K=%d ldy=%d: row solution %d (%s): %s; no usable alternate%s\n",
                     dt, t, n, k, ldy, row.solution_id, hl::hash16(row.sol_hash).c_str(), res.reason.c_str(),
                     hipblaslt_heuristic_on() ? " (heuristic arm follows)" : " (hipBLASEx fallback)");
        // T3 integration: say why the row did not resolve, in the REPORT pass's own terms (absent/moved/ambiguous: missing_index; found but
        // refused at the actual problem or over the workspace: unsupported)
        const hl::RowOutcome why_rejected = (res.unusable && !res.absent) ? hl::RowOutcome::Unsupported : hl::RowOutcome::MissingIndex;
        resolved.reject = why_rejected;
        if (hipblaslt_heuristic_on()) {
            resolved = hipblaslt_heuristic_algo(state, type, t, n, k, ldy, beta);
            if (!resolved.supported) resolved.reject = why_rejected;
        }
        return resolved;
    }
    if (res.kind == hl::ResolveKind::ByIndex) ++state.nk.applied_index;
    else if (res.kind == hl::ResolveKind::ByName) ++state.nk.applied_name;
    else ++state.nk.applied_alt;
    if (res.kind != hl::ResolveKind::ByIndex) {
        // the solution that runs is NOT the one the index named: E1 versus the index path (same math, last bits can differ)
        std::fprintf(stderr,
                     "prefill gemm: STRATA_HIPBLASLT_NAMEKEY: dtype=%s T=%d N=%d K=%d ldy=%d: row solution %d, applied %s -> index %d%s%s\n",
                     dt, t, n, k, ldy, row.solution_id, hl::resolve_kind_name(res.kind), res.index,
                     res.index != row.solution_id ? " (differs from the index-selected solution)" : " (same index)",
                     res.reason.empty() ? "" : (std::string("; ") + res.reason).c_str());
    }
    resolved.supported = true;
    resolved.algo = chosen;
    resolved.workspace_bytes = chosen_ws;
    if (verbose)
        std::fprintf(stderr, "prefill gemm: Lt solution=%d via=%s dtype=%s T=%d N=%d K=%d ldy=%d beta=%.9g workspace=%zu\n", res.index,
                     hl::resolve_kind_name(res.kind), dt, t, n, k, ldy, beta, chosen_ws);
    return resolved;
}

HipLtCachedAlgo resolve_hipblaslt_algo_base(HipLtState& state, strata::prefill::hipblaslt::InputType type, int t,
                                            int n, int k, int ldy, float beta) {
    uint32_t beta_bits = 0;
    static_assert(sizeof(beta_bits) == sizeof(beta));
    std::memcpy(&beta_bits, &beta, sizeof(beta));
    const HipLtCallKey key{type, t, n, k, ldy, beta_bits};
    const auto cached = state.cache.find(key);
    if (cached != state.cache.end()) return cached->second;

    HipLtCachedAlgo resolved;
    const bool verbose = std::getenv("STRATA_HIPBLASLT_VERBOSE") != nullptr;
    const auto* row = state.table.closest(type, n, k, ldy, t);
    if (!row && hipblaslt_heuristic_on()) {
        resolved = hipblaslt_heuristic_algo(state, type, t, n, k, ldy, beta);
        return state.cache.emplace(key, resolved).first->second;
    }
    if (!row) {
        resolved.reject = strata::prefill::hipblaslt::RowOutcome::MissingIndex;
        if (verbose) {
            std::fprintf(stderr, "prefill gemm: Lt fallback; no calibration for dtype=%s T=%d N=%d K=%d ldy=%d\n",
                         type == strata::prefill::hipblaslt::InputType::bf16 ? "bf16" : "f16", t, n, k, ldy);
        }
        return state.cache.emplace(key, resolved).first->second;
    }

    HipLtDescriptors desc;
    const hipDataType input_type = type == strata::prefill::hipblaslt::InputType::bf16 ? HIP_R_16BF : HIP_R_16F;
    if (!desc.init(input_type, t, n, k, ldy)) {
        return state.cache.emplace(key, resolved).first->second;
    }

    if (state.sw.namekey && row->has_names) {   // hipBLASLt program T2: V3 row, STRATA_HIPBLASLT_NAMEKEY=1
        resolved = hipblaslt_namekey_algo(state, *row, type, t, n, k, ldy, beta, desc);
        return state.cache.emplace(key, resolved).first->second;
    }

    std::vector<int> solution_ids{row->solution_id};
    std::vector<hipblasLtMatmulHeuristicResult_t> candidates;
        if (hipblaslt_ext::getAlgosFromIndex(state.handle, solution_ids, candidates) != HIPBLAS_STATUS_SUCCESS ||
        candidates.empty() || candidates.front().state != HIPBLAS_STATUS_SUCCESS ||
        hipblaslt_ext::getIndexFromAlgo(candidates.front().algo) != row->solution_id) {
        resolved.reject = strata::prefill::hipblaslt::RowOutcome::MissingIndex;
        if (verbose) {
            std::fprintf(stderr, "prefill gemm: Lt fallback; solution %d unavailable for T=%d N=%d K=%d ldy=%d\n",
                         row->solution_id, t, n, k, ldy);
        }
        return state.cache.emplace(key, resolved).first->second;
    }

    auto algo = candidates.front().algo;
#if defined(HIPBLASLT_VERSION_MAJOR) && (HIPBLASLT_VERSION_MAJOR * 100000 + HIPBLASLT_VERSION_MINOR * 100 + HIPBLASLT_VERSION_PATCH >= 100500)
    if (!row->kernel_name.empty()) {
        const std::string actual_name = hipblaslt_ext::getKernelNameFromAlgo(state.handle, algo);
        if (!actual_name.empty() && actual_name != row->kernel_name) {
            resolved.reject = strata::prefill::hipblaslt::RowOutcome::KernelMismatch;
            if (verbose) {
                std::fprintf(stderr, "prefill gemm: Lt fallback; solution %d kernel '%s' != V2 expected '%s'\n",
                             row->solution_id, actual_name.c_str(), row->kernel_name.c_str());
            }
            return state.cache.emplace(key, resolved).first->second;
        }
    }
#endif

    const float alpha = 1.0f;
    size_t required_workspace = 0;
    if (hipblaslt_ext::matmulIsAlgoSupported(state.handle, desc.op, &alpha, desc.a, desc.b, &beta, desc.c, desc.c,
                                             algo, required_workspace) != HIPBLAS_STATUS_SUCCESS) {
        if (verbose) {
            std::fprintf(stderr, "prefill gemm: Lt fallback; solution %d rejects actual T=%d N=%d K=%d ldy=%d beta=%.9g\n",
                         row->solution_id, t, n, k, ldy, beta);
        }
        if (hipblaslt_heuristic_on()) resolved = hipblaslt_heuristic_algo(state, type, t, n, k, ldy, beta);
        return state.cache.emplace(key, resolved).first->second;
    }

    resolved.supported = true;
    resolved.algo = algo;
    resolved.workspace_bytes = required_workspace;
    if (verbose) {
        std::fprintf(stderr,
                     "prefill gemm: Lt solution=%d dtype=%s T=%d N=%d K=%d ldy=%d beta=%.9g workspace=%zu\n",
                     row->solution_id, type == strata::prefill::hipblaslt::InputType::bf16 ? "bf16" : "f16", t, n,
                     k, ldy, beta, required_workspace);
    }
    return state.cache.emplace(key, resolved).first->second;
}

// T5 (STRATA_HIPBLASLT_AUTOTUNE): the algorithm of a call.  Without autotuned entries (the autotune off, or nothing covered) this IS the base lookup above,
// unchanged.  With them: a table row that resolved to its own algorithm wins (TABLE rows win); whatever the table did not serve (no row, a rejected row, or
// the heuristic standing in for one) takes the autotuned algorithm of the nearest T bucket when it is supported at the actual problem within the engine's
// workspace; else the base result (heuristic / hipBLASEx) stands.  Shapes held back by STRATA_HCD_EXACT are never autotuned, so they are untouched.
HipLtCachedAlgo resolve_hipblaslt_algo(HipLtState& state, strata::prefill::hipblaslt::InputType type, int t,
                                       int n, int k, int ldy, float beta) {
    if (state.autotuned.empty()) return resolve_hipblaslt_algo_base(state, type, t, n, k, ldy, beta);
    uint32_t beta_bits = 0;
    std::memcpy(&beta_bits, &beta, sizeof(beta));
    const HipLtCallKey key{type, t, n, k, ldy, beta_bits};
    const auto cached = state.cache.find(key);
    if (cached != state.cache.end()) return cached->second;
    const HipLtCachedAlgo base = resolve_hipblaslt_algo_base(state, type, t, n, k, ldy, beta);
    if (base.supported && !base.from_heuristic) return base;
    const HipLtAutoAlgo* a = state.autotuned.closest(type, n, k, ldy, t);
    if (a == nullptr) return base;
    HipLtDescriptors desc;
    const hipDataType input_type = type == strata::prefill::hipblaslt::InputType::bf16 ? HIP_R_16BF : HIP_R_16F;
    if (!desc.init(input_type, t, n, k, ldy)) return base;
    const float alpha = 1.0f;
    size_t required_workspace = 0;
    hipblasLtMatmulAlgo_t algo = a->algo;
    if (hipblaslt_ext::matmulIsAlgoSupported(state.handle, desc.op, &alpha, desc.a, desc.b, &beta, desc.c, desc.c, algo, required_workspace) !=
            HIPBLAS_STATUS_SUCCESS ||
        required_workspace > state.workspace_bytes)
        return base;
    HipLtCachedAlgo resolved;
    resolved.supported = true;
    resolved.algo = algo;
    resolved.workspace_bytes = required_workspace;
    resolved.autotuned = true;
    state.cache[key] = resolved;
    return resolved;
}

// the hipBLASLt solution index the tuning table gives this call (-1: none / unsupported)
int hipblaslt_solution_for(void* opaque_state, strata::prefill::hipblaslt::InputType type, int64_t t, int64_t n, int64_t k,
                           int64_t ldy, float beta) {
    auto* state = static_cast<HipLtState*>(opaque_state);
    if (!state || t <= 0 || n <= 0 || k <= 0 || t > INT_MAX || n > INT_MAX || k > INT_MAX || ldy > INT_MAX || ldy < n) return -1;
    const auto resolved = resolve_hipblaslt_algo(*state, type, (int) t, (int) n, (int) k, (int) ldy, beta);
    if (!resolved.supported || resolved.workspace_bytes > state->workspace_bytes) return -1;
    auto algo = resolved.algo;
    return hipblaslt_ext::getIndexFromAlgo(algo);
}

bool try_hipblaslt(void* opaque_state, strata::prefill::hipblaslt::InputType type, const uint16_t* x,
                   const uint16_t* w, float* y, int64_t t, int64_t n, int64_t k, int64_t ldy, float beta,
                   void* stream, int64_t ldx = 0) {
    auto* state = static_cast<HipLtState*>(opaque_state);
    if (!state || t <= 0 || n <= 0 || k <= 0 || t > INT_MAX || n > INT_MAX || k > INT_MAX || ldy > INT_MAX ||
        ldy < n) {
        return false;
    }
    const auto resolved = resolve_hipblaslt_algo(*state, type, (int) t, (int) n, (int) k, (int) ldy, beta);
    if (!resolved.supported) {
        ++state->fallbacks;
        hipblaslt_note_fallback(*state, type, (int) t, (int) n, (int) k, (int) ldy);
        hipblaslt_census_note(*state, type, (int) t, (int) n, (int) k, (int) ldy, strata::prefill::hipblaslt::Served::Fallback);
        return false;
    }
    if (resolved.workspace_bytes > state->workspace_bytes) {
        ++state->fallbacks;
        hipblaslt_note_fallback(*state, type, (int) t, (int) n, (int) k, (int) ldy);
        hipblaslt_census_note(*state, type, (int) t, (int) n, (int) k, (int) ldy, strata::prefill::hipblaslt::Served::Fallback);
        if (std::getenv("STRATA_HIPBLASLT_VERBOSE")) {
            std::fprintf(stderr, "prefill gemm: Lt fallback; solution needs %zu workspace bytes, have %zu\n",
                         resolved.workspace_bytes, state->workspace_bytes);
        }
        return false;
    }

    const float alpha = 1.0f;
    hipblasStatus_t status;
    if (state->desc_cap > 0) {   // pancake STRATA_HIPBLASLT_DESC_CACHE: the shape's cached set, the same contents as below
        const std::shared_ptr<HipLtCachedDesc> cd =
            hipblaslt_cached_descriptors(*state, type, (int) t, (int) n, (int) k, (int) ldy, (int) ldx);
        if (!cd) return false;
        std::lock_guard<std::mutex> launch(cd->launch_mu);
        status = hipblasLtMatmul(state->handle, cd->d.op, &alpha, w, cd->d.a, x, cd->d.b, &beta, y, cd->d.c, y, cd->d.c,
                                 &resolved.algo, state->workspace, state->workspace_bytes, (hipStream_t) stream);
    } else {
    HipLtDescriptors desc;
    const hipDataType input_type = type == strata::prefill::hipblaslt::InputType::bf16 ? HIP_R_16BF : HIP_R_16F;
    if (!desc.init(input_type, (int) t, (int) n, (int) k, (int) ldy, (int) ldx)) return false;
    status = hipblasLtMatmul(state->handle, desc.op, &alpha, w, desc.a, x, desc.b, &beta, y,
                             desc.c, y, desc.c, &resolved.algo, state->workspace,
                             state->workspace_bytes, (hipStream_t) stream);
    }
    if (status == HIPBLAS_STATUS_SUCCESS) {
        ++state->lt_launches;
        hipblaslt_census_note(*state, type, (int) t, (int) n, (int) k, (int) ldy,
                              resolved.autotuned ? strata::prefill::hipblaslt::Served::Autotuned
                              : resolved.from_heuristic ? strata::prefill::hipblaslt::Served::Heuristic : strata::prefill::hipblaslt::Served::Table);
        return true;
    }

    std::fprintf(stderr, "prefill gemm: hipBLASLt launch failed with status %d for T=%lld N=%lld K=%lld ldy=%lld; "
                         "dropping shape and falling back to hipBLASEx\n",
                 (int) status, (long long) t, (long long) n, (long long) k, (long long) ldy);
    if (beta != 0.0f && !strata::prefill::hipblaslt::hipblaslt_prelaunch_error((int) status)) {
        std::fprintf(stderr, "prefill gemm: refusing a fallback after hipBLASLt failed with nonzero beta\n");
        std::exit(1);
    }
    auto* mutable_state = static_cast<HipLtState*>(opaque_state);
    uint32_t beta_bits = 0;
    std::memcpy(&beta_bits, &beta, sizeof(beta_bits));
    auto cached = mutable_state->cache.find(HipLtCallKey{type, (int) t, (int) n, (int) k, (int) ldy, beta_bits});
    if (cached != mutable_state->cache.end()) cached->second.supported = false;
    ++mutable_state->fallbacks;
    hipblaslt_note_fallback(*mutable_state, type, (int) t, (int) n, (int) k, (int) ldy);
    hipblaslt_census_note(*mutable_state, type, (int) t, (int) n, (int) k, (int) ldy, strata::prefill::hipblaslt::Served::Fallback);
    return false;
}

// T3: the exit summary also runs from an atexit hook, so a std::exit of the process still prints it; only the destructor and this hook print,
// kill -9 / SIGTERM lose it (the engine installs no signal handler; the bench stages stop it cleanly).
static void hipblaslt_register_live(HipLtState* st) {
    if (!st->sw.report && std::getenv("STRATA_HIPBLASLT_VERBOSE") == nullptr) return;
    static const bool installed = [] {
        std::atexit([] { if (g_hiplt_live) g_hiplt_live->print_exit_summary(); });
        return true;
    }();
    (void) installed;
    g_hiplt_live = st;
}

// T4: STRATA_HIPBLASLT_WARMUP=1 (default off).  hipBLASLt 1.5.0 keeps its solution catalogs compressed on disk and unpacks one on first
// use, which lands on the first request's prompt.  Run each shape of the table once at engine start (zero inputs, beta 0, results
// discarded) so the unpack happens before "ready".  The shapes come from the table (hipblaslt_policy.hpp warm_plan); the call goes
// through try_hipblaslt, the path a real prompt takes, so descriptors and the algorithm cache are warm as well.
struct LtWarmBackend final : strata::prefill::hipblaslt::WarmBackend {
    HipLtState* state;
    void* stream;
    const uint16_t* w;
    const uint16_t* x;
    float* y;
    LtWarmBackend(HipLtState* s, void* st, const uint16_t* w_, const uint16_t* x_, float* y_) : state(s), stream(st), w(w_), x(x_), y(y_) {}
    bool run(const strata::prefill::hipblaslt::WarmShape& shape) override {
        if (!try_hipblaslt(state, shape.type, x, w, y, shape.t, shape.n, shape.k, shape.ldy, 0.0f, stream)) return false;
        return hipStreamSynchronize((hipStream_t) stream) == hipSuccess;
    }
};

void hipblaslt_warm_at_init(void* opaque_state, void* stream) {
    namespace hl = strata::prefill::hipblaslt;
    auto* state = static_cast<HipLtState*>(opaque_state);
    if (!state || !state->sw.warmup) return;
    const hl::WarmPlan plan = hl::warm_plan(state->table.rows(), state->sw.warmup_max_bytes);
    if (plan.shapes.empty()) {
        std::fprintf(stderr, "prefill gemm: STRATA_HIPBLASLT_WARMUP: nothing to warm (%zu table rows, %zu over the %llu MiB cap)\n",
                     state->table.rows().size(), plan.skipped.size(), (unsigned long long) (state->sw.warmup_max_bytes >> 20));
        return;
    }
    void* buf = nullptr;
    if (hipMalloc(&buf, (size_t) plan.buffer_bytes) != hipSuccess) {
        (void) hipGetLastError();
        std::fprintf(stderr, "prefill gemm: STRATA_HIPBLASLT_WARMUP: cannot allocate %llu MiB; not warming\n",
                     (unsigned long long) (plan.buffer_bytes >> 20));
        return;
    }
    (void) hipMemset(buf, 0, (size_t) plan.buffer_bytes);   // zeros: no NaN work, and the results are thrown away
    // one buffer serves every shape: W[n,k] and X[t,k] (16 bit) first, Y (f32) after them; each shape uses a prefix that fits its bytes() (WarmShape offsets)
    const auto launches = state->lt_launches;
    const auto fallbacks = state->fallbacks;
    LtWarmBackend backend(state, stream, (const uint16_t*) buf, (const uint16_t*) buf, (float*) buf);
    struct Placed final : hl::WarmBackend {
        LtWarmBackend& inner;
        char* base;
        explicit Placed(LtWarmBackend& i, void* b) : inner(i), base((char*) b) {}
        bool run(const hl::WarmShape& s) override {
            inner.w = (const uint16_t*) base;
            inner.x = (const uint16_t*) (base + s.x_offset());
            inner.y = (float*) (base + s.y_offset());
            return inner.run(s);
        }
    } placed(backend, buf);
    const auto t0 = std::chrono::steady_clock::now();
    const hl::WarmSummary sum = hl::run_warmup(plan, placed, [t0] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    });
    (void) hipStreamSynchronize((hipStream_t) stream);
    (void) hipFree(buf);
    state->lt_launches = launches;     // the warm-up is not prompt traffic: keep the VERBOSE summary honest
    state->fallbacks = fallbacks;
    state->fallback_shapes.clear();
    { std::lock_guard<std::mutex> lk(state->census_mu); state->census.clear(); }   // T3: the warm-up is not prompt traffic
    std::fprintf(stderr, "prefill gemm: STRATA_HIPBLASLT_WARMUP: %d shapes ran, %d failed, %d over the cap, %.2f s (slowest %.2f s: %s N=%d K=%d T=%d)\n",
                 sum.ran, sum.failed, sum.skipped, sum.seconds, sum.slowest_seconds,
                 sum.slowest.type == hl::InputType::bf16 ? "bf16" : "f16", sum.slowest.n, sum.slowest.k, sum.slowest.t);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// hipBLASLt program T5 (STRATA_HIPBLASLT_AUTOTUNE=1, default off; exactness class E1: a timed winner can differ from the table's solution and from
// hipBLASEx in the last bit).  At engine start, before "ready", the shapes the table does not serve (rejected rows, the SHAPES file, and the built-in
// seed list where no row serves a shape family) are timed: the heuristic's top-N candidates (heuristic#0 is the incumbent) are gated against hipBLASEx on
// the same operands and timed with the tuner's `--measure amd` method (clock ramp, rotating operand sets, median, successive halving; the logic is
// hipblaslt_autotune.hpp / hipblaslt_timing.hpp).  A candidate replaces the incumbent only by more than the margin; else the heuristic result stays.
// It runs on the engine's own handle and stream, never inside a graph capture and never on a request.  The pure decisions are host-tested; this is the
// thin adapter (box only).
namespace hla = strata::prefill::hipblaslt;

__global__ void k_at_fill(uint16_t* p, size_t n, uint32_t seed, int bf16) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        uint32_t x = (uint32_t) i * 2654435761u ^ (uint32_t) (i >> 32) * 97531u ^ seed;
        x ^= x >> 15;
        x *= 2246822519u;
        x ^= x >> 13;
        x *= 3266489917u;
        x ^= x >> 16;
        const float f = (float) ((int) (x & 0xFFFFu) - 32768) * (1.0f / 32768.0f);   // [-1, 1)
        p[i] = bf16 ? (uint16_t) (__float_as_uint(f) >> 16) : (uint16_t) __half_as_ushort(__float2half(f));
    }
}
__global__ void k_at_canary(float* p, size_t n, float v) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) p[i] = v;
}
// the tuner's k_err / k_pad (tools/hip/tune_hipblaslt.cpp): error of `got` against `ref` over the n x t block, and the writes into the ldy padding
__global__ void k_at_err(const float* ref, const float* got, int n, int ld, int t, double* part_d2, double* part_r2, float* part_max, int* part_bad) {
    __shared__ double sd[256], sr[256];
    __shared__ float sm[256];
    __shared__ int sb[256];
    double d2 = 0, r2 = 0;
    float mx = 0;
    int bad = 0;
    const size_t total = (size_t) n * t;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t) gridDim.x * blockDim.x) {
        const size_t col = i / n, row = i % n;
        const size_t idx = col * ld + row;
        const float r = ref[idx], g = got[idx];
        const float d = g - r;
        if (!isfinite(r) || !isfinite(g)) {
            bad = 1;
            continue;
        }
        d2 += (double) d * d;
        r2 += (double) r * r;
        mx = fmaxf(mx, fabsf(d));
    }
    sd[threadIdx.x] = d2;
    sr[threadIdx.x] = r2;
    sm[threadIdx.x] = mx;
    sb[threadIdx.x] = bad;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) {
            sd[threadIdx.x] += sd[threadIdx.x + s];
            sr[threadIdx.x] += sr[threadIdx.x + s];
            sm[threadIdx.x] = fmaxf(sm[threadIdx.x], sm[threadIdx.x + s]);
            sb[threadIdx.x] |= sb[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        part_d2[blockIdx.x] = sd[0];
        part_r2[blockIdx.x] = sr[0];
        part_max[blockIdx.x] = sm[0];
        part_bad[blockIdx.x] = sb[0];
    }
}
__global__ void k_at_pad(const float* y, int n, int ld, int t, float canary, unsigned long long* cnt) {
    const size_t w = (size_t) (ld - n), total = w * t;
    unsigned long long local = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t) gridDim.x * blockDim.x) {
        const size_t col = i / w, row = (size_t) n + i % w;
        if (y[col * ld + row] != canary) ++local;
    }
    if (local) atomicAdd(cnt, local);
}

struct LtAutotuneBackend : hla::AutotuneBackend {   // not final: the dual-dispatch pass (PfDenseBackend) derives from it
    static constexpr int kBlocks = 1024;
    static constexpr float kCanary = 123456.25f;
    HipLtState& st;
    hipStream_t stream;
    cublasHandle_t blas;
    char* arena;
    size_t arena_bytes;
    hla::AutoShape cur;
    std::unique_ptr<HipLtDescriptors> desc;
    std::vector<hipblasLtMatmulAlgo_t> algos;   // parallel to the candidate list handed out by candidates()
    std::vector<const uint16_t*> w, x;
    float* ref = nullptr;
    float* dy = nullptr;
    int nrot = 1;
    double* d2 = nullptr;
    double* r2 = nullptr;
    float* mx = nullptr;
    int* bad = nullptr;
    unsigned long long* pad = nullptr;
    hipEvent_t e0 = nullptr, e1 = nullptr;
    bool ready = false;
    const float alpha = 1.0f, beta = 0.0f;

    LtAutotuneBackend(HipLtState& s, hipStream_t str, cublasHandle_t b, char* a, size_t bytes)
        : st(s), stream(str), blas(b), arena(a), arena_bytes(bytes) {
        ready = hipMalloc((void**) &d2, kBlocks * sizeof(double)) == hipSuccess && hipMalloc((void**) &r2, kBlocks * sizeof(double)) == hipSuccess &&
                hipMalloc((void**) &mx, kBlocks * sizeof(float)) == hipSuccess && hipMalloc((void**) &bad, kBlocks * sizeof(int)) == hipSuccess &&
                hipMalloc((void**) &pad, sizeof(unsigned long long)) == hipSuccess && hipEventCreate(&e0) == hipSuccess && hipEventCreate(&e1) == hipSuccess;
    }
    ~LtAutotuneBackend() override {
        (void) hipFree(d2);
        (void) hipFree(r2);
        (void) hipFree(mx);
        (void) hipFree(bad);
        (void) hipFree(pad);
        if (e0) (void) hipEventDestroy(e0);
        if (e1) (void) hipEventDestroy(e1);
    }

    bool candidates(const hla::AutoShape& s, int top_n, std::vector<hla::AutoCand>& out, std::string& err) override {
        cur = s;
        algos.clear();
        desc = std::make_unique<HipLtDescriptors>();
        const hipDataType it = s.type == hla::InputType::bf16 ? HIP_R_16BF : HIP_R_16F;
        if (!desc->init(it, s.t, s.n, s.k, s.ldy)) {
            err = "descriptor creation failed";
            return false;
        }
        hipblasLtMatmulPreference_t pref = nullptr;
        if (hipblasLtMatmulPreferenceCreate(&pref) != HIPBLAS_STATUS_SUCCESS) {
            err = "preference creation failed";
            return false;
        }
        const uint64_t max_ws = st.workspace_bytes;
        (void) hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));
        std::vector<hipblasLtMatmulHeuristicResult_t> hs((size_t) std::max(1, top_n));
        int found = 0;
        const hipblasStatus_t status =
            hipblasLtMatmulAlgoGetHeuristic(st.handle, desc->op, desc->a, desc->b, desc->c, desc->c, pref, top_n, hs.data(), &found);
        (void) hipblasLtMatmulPreferenceDestroy(pref);
        if (status != HIPBLAS_STATUS_SUCCESS) {
            err = "hipblasLtMatmulAlgoGetHeuristic status " + std::to_string((int) status);
            return false;
        }
        std::vector<hla::RawCand> raw;
        for (int i = 0; i < found && i < top_n; ++i) {
            hla::RawCand r;
            r.c.heur_index = i;
            r.state_ok = hs[(size_t) i].state == HIPBLAS_STATUS_SUCCESS;
            r.c.workspace = hs[(size_t) i].workspaceSize;
            if (r.state_ok) {
                hipblasLtMatmulAlgo_t algo = hs[(size_t) i].algo;
                size_t req = 0;
                r.supported = hipblaslt_ext::matmulIsAlgoSupported(st.handle, desc->op, &alpha, desc->a, desc->b, &beta, desc->c, desc->c, algo, req) ==
                              HIPBLAS_STATUS_SUCCESS;
                r.c.solution_id = hipblaslt_ext::getIndexFromAlgo(algo);
                r.c.name = hipblaslt_ext::getSolutionNameFromAlgo(st.handle, algo);
                r.c.sol_hash = hla::fnv1a64(r.c.name);
                r.c.kern_hash = hla::fnv1a64(hipblaslt_ext::getKernelNameFromAlgo(st.handle, algo));
            }
            raw.push_back(std::move(r));
        }
        out = hla::filter_candidates(raw, st.workspace_bytes, st.at_sw.splitk);
        for (const auto& c : out) algos.push_back(hs[(size_t) c.heur_index].algo);
        return true;
    }

    virtual bool run_lt(size_t i, int r, float* out) {
        return hipblasLtMatmul(st.handle, desc->op, &alpha, w[(size_t) r], desc->a, x[(size_t) r], desc->b, &beta, out, desc->c, out, desc->c, &algos[i],
                               st.workspace, st.workspace_bytes, stream) == HIPBLAS_STATUS_SUCCESS;
    }
    bool run_ref(int r, float* out) {
        const auto dt = cur.type == hla::InputType::bf16 ? CUDA_R_16BF : CUDA_R_16F;
        return cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, cur.n, cur.t, cur.k, &alpha, w[(size_t) r], dt, cur.k, x[(size_t) r], dt, cur.k, &beta, out,
                            CUDA_R_32F, cur.ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
    }
    void canary(float* p) {
        k_at_canary<<<2048, 256, 0, stream>>>(p, (size_t) cur.ldy * (size_t) cur.t, kCanary);
    }

    bool begin(const hla::AutoShape& s, std::string& why) override {
        cur = s;
        if (!ready) {
            why = "scratch buffers could not be created";
            return false;
        }
        const uint64_t setb = s.set_bytes(), outb = s.out_bytes();
        if (setb + outb > arena_bytes) {
            why = "needs " + std::to_string((setb + outb) >> 20) + " MiB of scratch, " + std::to_string(arena_bytes >> 20) + " MiB available (STRATA_HIPBLASLT_AUTOTUNE_MAX_MIB)";
            return false;
        }
        // rotating operand sets (cache / clock rotation): about 128 MiB of operands, at most 4 sets, as many as the scratch holds
        nrot = tune_logic::rotation_sets((size_t) setb, (size_t) (128ull << 20), 4, (size_t) outb, (size_t) (arena_bytes + arena_bytes / 9));
        while (nrot > 1 && (uint64_t) nrot * setb + outb > arena_bytes) --nrot;
        w.assign((size_t) nrot, nullptr);
        x.assign((size_t) nrot, nullptr);
        size_t off = 0;
        const size_t wb = (size_t) hla::AutoShape::up256(2ull * (uint64_t) s.n * (uint64_t) s.k), xb = (size_t) hla::AutoShape::up256(2ull * (uint64_t) s.t * (uint64_t) s.k);
        for (int r = 0; r < nrot; ++r) {
            w[(size_t) r] = (const uint16_t*) (arena + off);
            off += wb;
            x[(size_t) r] = (const uint16_t*) (arena + off);
            off += xb;
        }
        const size_t yb = (size_t) hla::AutoShape::up256(4ull * (uint64_t) s.ldy * (uint64_t) s.t);
        ref = (float*) (arena + off);
        dy = (float*) (arena + off + yb);
        const uint32_t seed = 0x5A17C3u + (uint32_t) s.n * 31u + (uint32_t) s.k * 17u + (uint32_t) s.t + (s.type == hla::InputType::bf16 ? 0xB16u : 0xF16u);
        const int bf = s.type == hla::InputType::bf16 ? 1 : 0;
        k_at_fill<<<2048, 256, 0, stream>>>((uint16_t*) w[0], (size_t) s.n * (size_t) s.k, seed, bf);
        k_at_fill<<<2048, 256, 0, stream>>>((uint16_t*) x[0], (size_t) s.t * (size_t) s.k, seed ^ 0x9E3779B9u, bf);
        for (int r = 1; r < nrot; ++r) {
            (void) hipMemcpyAsync((void*) w[(size_t) r], w[0], (size_t) 2 * s.n * s.k, hipMemcpyDeviceToDevice, stream);
            (void) hipMemcpyAsync((void*) x[(size_t) r], x[0], (size_t) 2 * s.t * s.k, hipMemcpyDeviceToDevice, stream);
        }
        canary(ref);
        if (!run_ref(0, ref)) {
            (void) hipStreamSynchronize(stream);
            why = "the reference hipblasGemmEx failed";
            return false;
        }
        if (hipStreamSynchronize(stream) != hipSuccess || hipGetLastError() != hipSuccess) {
            why = "the operand or reference kernels failed";
            return false;
        }
        return true;
    }

    hla::AutoErr measure() {
        hla::AutoErr e;
        e.launched = true;
        unsigned long long padn = 0;
        if (cur.ldy > cur.n) {
            (void) hipMemsetAsync(pad, 0, sizeof(unsigned long long), stream);
            k_at_pad<<<1024, 256, 0, stream>>>(dy, cur.n, cur.ldy, cur.t, kCanary, pad);
            (void) hipMemcpyAsync(&padn, pad, sizeof(padn), hipMemcpyDeviceToHost, stream);
            (void) hipStreamSynchronize(stream);
        }
        k_at_err<<<kBlocks, 256, 0, stream>>>(ref, dy, cur.n, cur.ldy, cur.t, d2, r2, mx, bad);
        std::vector<double> h1(kBlocks), h2(kBlocks);
        std::vector<float> h3(kBlocks);
        std::vector<int> h4(kBlocks);
        (void) hipMemcpyAsync(h1.data(), d2, kBlocks * sizeof(double), hipMemcpyDeviceToHost, stream);
        (void) hipMemcpyAsync(h2.data(), r2, kBlocks * sizeof(double), hipMemcpyDeviceToHost, stream);
        (void) hipMemcpyAsync(h3.data(), mx, kBlocks * sizeof(float), hipMemcpyDeviceToHost, stream);
        (void) hipMemcpyAsync(h4.data(), bad, kBlocks * sizeof(int), hipMemcpyDeviceToHost, stream);
        (void) hipStreamSynchronize(stream);
        double sd = 0, sr = 0;
        float m = 0;
        int b = 0;
        for (int i = 0; i < kBlocks; ++i) {
            sd += h1[(size_t) i];
            sr += h2[(size_t) i];
            m = std::max(m, h3[(size_t) i]);
            b |= h4[(size_t) i];
        }
        e.padding_writes = (size_t) padn;
        if (b) {
            e.finite = false;
            e.rel_l2 = e.max_abs = std::numeric_limits<double>::infinity();
            return e;
        }
        e.rel_l2 = std::sqrt(sd / std::max(sr, 1e-300));
        e.max_abs = (double) m;
        return e;
    }

    hla::AutoErr check(size_t i) override {
        canary(dy);
        if (!run_lt(i, 0, dy)) {
            (void) hipStreamSynchronize(stream);
            return hla::AutoErr{};   // launched = false
        }
        if (hipStreamSynchronize(stream) != hipSuccess) return hla::AutoErr{};
        return measure();
    }

    void ramp(double seconds) override {
        const auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds) {
            for (int i = 0; i < 4; ++i) (void) run_ref(i % nrot, dy);
            (void) hipStreamSynchronize(stream);
        }
    }

    double batch(int entry, int iters) override {
        (void) hipEventRecord(e0, stream);
        bool good = true;
        for (int i = 0; i < iters; ++i) good = (entry < 0 ? run_ref(i % nrot, dy) : run_lt((size_t) entry, i % nrot, dy)) && good;
        (void) hipEventRecord(e1, stream);
        (void) hipEventSynchronize(e1);
        float ms = 0;
        (void) hipEventElapsedTime(&ms, e0, e1);
        return good ? (double) ms / iters : -1.0;
    }

    void end() override { (void) hipStreamSynchronize(stream); }
};

// A cache row's solution as an algorithm of this build, checked at the row's own shape: the catalog entry with the row's solution-name hash (index
// first, then name, hipblaslt_names.hpp resolve_by_name), loadable, supported, within the engine workspace.
static bool hipblaslt_autotune_cached_algo(HipLtState& st, const hla::CacheRow& row, const HipLtCatalog& cat, hipblasLtMatmulAlgo_t& out_algo,
                                           size_t& out_ws, std::string& why) {
    HipLtDescriptors desc;
    const hipDataType it = row.shape.type == hla::InputType::bf16 ? HIP_R_16BF : HIP_R_16F;
    if (!desc.init(it, row.shape.t, row.shape.n, row.shape.k, row.shape.ldy)) {
        why = "descriptor creation failed";
        return false;
    }
    const float alpha = 1.0f, beta = 0.0f;
    hipblasLtMatmulAlgo_t chosen{};
    size_t chosen_ws = 0;
    const auto usable = [&](const hla::AlgoInfo& a, std::string& w) {
        std::vector<int> ids{a.index};
        std::vector<hipblasLtMatmulHeuristicResult_t> cand;
        if (hipblaslt_ext::getAlgosFromIndex(st.handle, ids, cand) != HIPBLAS_STATUS_SUCCESS || cand.empty() || cand.front().state != HIPBLAS_STATUS_SUCCESS ||
            hipblaslt_ext::getIndexFromAlgo(cand.front().algo) != a.index) {
            w = "index " + std::to_string(a.index) + " cannot be loaded";
            return false;
        }
        auto algo = cand.front().algo;
        if (hla::fnv1a64(hipblaslt_ext::getSolutionNameFromAlgo(st.handle, algo)) != a.sol_hash) {
            w = "index " + std::to_string(a.index) + " loads another solution than the catalog lists";
            return false;
        }
        size_t req = 0;
        if (hipblaslt_ext::matmulIsAlgoSupported(st.handle, desc.op, &alpha, desc.a, desc.b, &beta, desc.c, desc.c, algo, req) != HIPBLAS_STATUS_SUCCESS) {
            w = "rejects the shape";
            return false;
        }
        if (req > st.workspace_bytes) {
            w = "needs more workspace than the engine has";
            return false;
        }
        chosen = algo;
        chosen_ws = req;
        return true;
    };
    hla::NameKeyRow nr;
    nr.solution_id = row.solution_id;
    nr.sol_hash = row.sol_hash;
    nr.kern_hash = row.kern_hash;
    const hla::NameResolution res = hla::resolve_by_name(nr, cat.info, cat.hash, usable);
    if (res.kind != hla::ResolveKind::ByIndex && res.kind != hla::ResolveKind::ByName) {
        why = res.reason;
        return false;
    }
    out_algo = chosen;
    out_ws = chosen_ws;
    return true;
}

// The pass.  Returns how many rejected table rows the autotune covers (the T3 STRICT rule reads it).
static size_t hipblaslt_autotune_run(HipLtState& st, void* stream, void* blas) {
    const hla::AutotuneSwitches& sw = st.at_sw;
    const hla::EnvGetter env = hla::process_env();
    const auto t_start = std::chrono::steady_clock::now();
    if (stream != nullptr) {
        hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing((hipStream_t) stream, &cs) == hipSuccess && cs != hipStreamCaptureStatusNone) {
            std::fprintf(stderr, "prefill gemm: STRATA_HIPBLASLT_AUTOTUNE: the stream is inside a graph capture: not timing (the autotune never runs inside a capture)\n");
            return 0;
        }
    }
    // the table rows that did not resolve to their own algorithm (the same lookup a prompt GEMM does; cached by WARM / REPORT already)
    std::vector<hla::AutoShape> rejected;
    for (const auto& row : st.table.rows()) {
        const HipLtCachedAlgo r = resolve_hipblaslt_algo(st, row.type, row.t_bucket, row.n, row.k, row.ldy, 0.0f);
        if (r.supported && !r.from_heuristic && !r.autotuned && r.workspace_bytes <= st.workspace_bytes) continue;
        hla::AutoShape s;
        s.type = row.type;
        s.n = row.n;
        s.k = row.k;
        s.ldy = row.ldy;
        s.t = row.t_bucket;
        rejected.push_back(s);
    }
    std::vector<hla::AutoShape> file_shapes;
    if (!sw.shapes_file.empty()) {
        std::ifstream in(sw.shapes_file);
        if (!in) {
            std::fprintf(stderr, "prefill gemm: STRATA_HIPBLASLT_AUTOTUNE: cannot open STRATA_HIPBLASLT_AUTOTUNE_SHAPES=%s; using the rejected rows and the built-in list\n",
                         sw.shapes_file.c_str());
        } else {
            std::ostringstream os;
            os << in.rdbuf();
            std::vector<std::string> errs;
            file_shapes = hla::parse_shape_lines(os.str(), errs);
            for (const auto& e : errs) std::fprintf(stderr, "prefill gemm: STRATA_HIPBLASLT_AUTOTUNE_SHAPES: %s\n", e.c_str());
        }
    }
    size_t free_b = 0, total_b = 0;
    if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) {
        (void) hipGetLastError();
        free_b = 0;
    }
    const uint64_t arena_cap = std::min<uint64_t>(sw.max_bytes, (uint64_t) free_b / 2);
    const char* hcd = std::getenv("STRATA_HCD_EXACT");   // as prefill.cpp reads it: a leading '1'
    const bool hcd_on = hcd != nullptr && hcd[0] == '1';
    const hla::AutotunePlan plan = hla::plan_shapes(
        rejected, hla::builtin_seed_shapes(), file_shapes,
        [&](hla::InputType t, int n, int k, int ldy) { return st.table.closest(t, n, k, ldy, 1) != nullptr; }, hcd_on, arena_cap);
    hla::AutotuneSummary sum;
    sum.skipped_memory = plan.skipped_memory.size();
    sum.pinned = plan.pinned.size();
    sum.budget_s = sw.budget_s;
    std::fprintf(stderr,
                 "prefill gemm: STRATA_HIPBLASLT_AUTOTUNE: on (E1, may differ from the table in the last bit): %zu table rows rejected, %zu shapes planned "
                 "(%zu over the %llu MiB scratch cap, %zu pinned by STRATA_HCD_EXACT), N=%d budget=%.0f s margin=%.2f%% splitk=%d\n",
                 rejected.size(), plan.shapes.size(), plan.skipped_memory.size(), (unsigned long long) (arena_cap >> 20), plan.pinned.size(), sw.top_n,
                 sw.budget_s, sw.margin_pct, sw.splitk ? 1 : 0);
    for (const auto& s : plan.skipped_memory)
        std::fprintf(stderr, "prefill gemm: STRATA_HIPBLASLT_AUTOTUNE: skipped %s: needs %llu MiB of scratch (raise STRATA_HIPBLASLT_AUTOTUNE_MAX_MIB)\n",
                     hla::shape_text(s).c_str(), (unsigned long long) (s.min_bytes() >> 20));

    if (plan.shapes.empty()) {   // nothing to time or read: no catalog is built, no scratch is allocated
        sum.rejected_rows = rejected.size();
        sum.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        st.at_summary = sum;
        st.at_ran = true;
        std::fprintf(stderr, "prefill gemm: %s\n", hla::autotune_summary_line(sum).c_str());
        return 0;
    }
    const HipLtCatalog& cat_bf = hipblaslt_catalog(st, hla::InputType::bf16);
    const HipLtCatalog& cat_f16 = hipblaslt_catalog(st, hla::InputType::f16);

    // the cache file of this build
    hla::CacheKey key;
    key.arch = st.arch;
    key.version = st.version;
    key.cat_bf16 = cat_bf.hash;
    key.cat_f16 = cat_f16.hash;
    key.splitk = sw.splitk;
    hla::AutotuneConfig cfg;
    cfg.top_n = sw.top_n;
    cfg.budget_s = sw.budget_s;
    cfg.margin_pct = sw.margin_pct;
    const std::string cache_dir = (cat_bf.info.empty() && cat_f16.info.empty()) ? std::string() : hla::autotune_cache_dir(sw, env);
    const std::string cache_path = cache_dir.empty() ? std::string() : cache_dir + "/" + hla::autotune_cache_file_name(key);
    std::vector<hla::CacheRow> old_rows;
    if (!cache_path.empty()) {
        std::ifstream in(cache_path, std::ios::binary);
        if (in) {
            std::ostringstream os;
            os << in.rdbuf();
            std::string why;
            if (hla::parse_cache(os.str(), key, old_rows, why)) {
                sum.cache_read = true;
                std::fprintf(stderr, "prefill gemm: STRATA_HIPBLASLT_AUTOTUNE: cache file %s: %zu rows\n", cache_path.c_str(), old_rows.size());
            } else {
                old_rows.clear();
                std::fprintf(stderr, "prefill gemm: STRATA_HIPBLASLT_AUTOTUNE: refusing cache file %s: %s; timing again (the file is not read or deleted)\n",
                             cache_path.c_str(), why.c_str());
            }
        }
    }
    std::vector<hla::AutoResult> all_results;
    std::vector<hla::AutoShape> to_time;
    for (const auto& s : plan.shapes) {
        const hla::CacheRow* hit = nullptr;
        for (const auto& r : old_rows)
            if (r.shape == s) hit = &r;
        hipblasLtMatmulAlgo_t algo{};
        size_t ws = 0;
        std::string why;
        if (hit != nullptr && hipblaslt_autotune_cached_algo(st, *hit, hit->shape.type == hla::InputType::bf16 ? cat_bf : cat_f16, algo, ws, why)) {
            st.autotuned.put(s, HipLtAutoAlgo{algo, ws});
            hla::AutoResult r;
            r.shape = s;
            r.outcome = hla::AutoOutcome::Cached;
            r.chosen.solution_id = hit->solution_id;
            r.chosen.sol_hash = hit->sol_hash;
            r.chosen.workspace = ws;
            r.ms = hit->ms;
            r.ms_heur = hit->ms_heur;
            r.ms_blas = hit->ms_blas;
            ++sum.cached;
            std::fprintf(stderr, "prefill gemm: %s\n", hla::autotune_decision_line(r, hit->kept ? "cached, heuristic kept" : "cached").c_str());
            all_results.push_back(r);
        } else {
            if (hit != nullptr) std::fprintf(stderr, "prefill gemm: STRATA_HIPBLASLT_AUTOTUNE: cache row for %s not usable (%s): timing it again\n", hla::shape_text(s).c_str(), why.c_str());
            to_time.push_back(s);
        }
    }

    if (!to_time.empty()) {
        uint64_t need = 0;
        for (const auto& s : to_time) need = std::max<uint64_t>(need, std::min<uint64_t>(arena_cap, s.min_bytes() + 3ull * s.set_bytes()));
        void* arena = nullptr;
        if (hipMalloc(&arena, (size_t) need) != hipSuccess) {
            (void) hipGetLastError();
            std::fprintf(stderr, "prefill gemm: STRATA_HIPBLASLT_AUTOTUNE: cannot allocate %llu MiB of scratch; not timing\n", (unsigned long long) (need >> 20));
        } else {
            LtAutotuneBackend backend(st, (hipStream_t) stream, (cublasHandle_t) blas, (char*) arena, (size_t) need);
            const auto clock_now = [t_start] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count(); };
            const hla::AutotuneRun run = hla::run_autotune(to_time, backend, cfg, clock_now, [&](const hla::AutoResult& r) {
                if (hla::autotune_covers(r.outcome) && r.cand >= 0 && (size_t) r.cand < backend.algos.size())
                    st.autotuned.put(r.shape, HipLtAutoAlgo{backend.algos[(size_t) r.cand], (size_t) r.chosen.workspace});
                std::fprintf(stderr, "prefill gemm: %s\n", hla::autotune_decision_line(r, hla::autotune_outcome_name(r.outcome)).c_str());
            });
            (void) hipStreamSynchronize((hipStream_t) stream);
            for (const auto& r : run.results) {
                hla::tally(sum, r);
                all_results.push_back(r);
            }
            // the cache file: this run's rows merged over the old ones; never a table, written through a temp file
            const auto fresh = hla::cache_rows_from(run.results);
            if (!cache_path.empty() && !fresh.empty()) {
                std::string err;
                if (hla::write_cache_file(cache_path, hla::format_cache(key, cfg, hla::merge_cache_rows(old_rows, fresh)), st.table_path, err)) {
                    sum.cache_written = true;
                    std::fprintf(stderr, "prefill gemm: STRATA_HIPBLASLT_AUTOTUNE: cache file written: %s (%zu new rows)\n", cache_path.c_str(), fresh.size());
                } else {
                    std::fprintf(stderr, "prefill gemm: STRATA_HIPBLASLT_AUTOTUNE: cache file not written: %s\n", err.c_str());
                }
            }
        }
        (void) hipFree(arena);
    }
    sum.planned = (int) plan.shapes.size();
    sum.rejected_rows = rejected.size();
    sum.covered_rows = hla::count_covered_rows(rejected, all_results);
    sum.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    st.at_summary = sum;
    st.at_ran = true;
    st.cache.clear();   // the algorithm memo: lookups now see the autotuned entries (table rows still win, see resolve_hipblaslt_algo)
    std::fprintf(stderr, "prefill gemm: %s\n", hla::autotune_summary_line(sum).c_str());
    return sum.covered_rows;
}

void hipblaslt_autotune_at_init(void* opaque_state, void* stream, void* blas) {
    auto* st = static_cast<HipLtState*>(opaque_state);
    if (!st || !st->at_sw.on) return;
    const size_t covered = hipblaslt_autotune_run(*st, stream, blas);
    if (st->at_strict_deferred) {   // T3: STRICT=2 / MIN_APPLIED were held back for the autotune to cover rejected rows
        const hla::StrictVerdict sv = hla::decide_strict_autotune(st->sw, st->table_report, covered);
        if (sv.stop) {
            std::fprintf(stderr, "prefill gemm: %s\n", sv.message.c_str());
            std::exit(1);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// Per-shape dual dispatch (STRATA_PF_DISPATCH = off | table | auto, default off; pf_dispatch.hpp has the decisions and the file format).  For each
// prompt GEMM shape: the library (hipBLASLt, tuned table / T5 autotune / heuristic / hipBLASEx as the engine serves it today) or OUR dense WMMA kernel
// (wmma_gemm.cu: f16 strata_pf_gemm_f16, bf16 strata_pf_gemm_bf16_ld behind STRATA_PF_DISPATCH_BF16=1), from a MEASURED table.  Exactness class E1.
// Unset / off: pf_dispatch_route() answers kPfLegacy before it looks at anything and the dispatch order is the one of a build without this block.
// The route is asked by Gemm::f16 (before the STRATA_PF_GEMM line) and Gemm::bf16 (before try_hipblaslt); the HC-down shape pinned by
// STRATA_HCD_EXACT=1 is never routed (pf_dispatch.hpp is_hcd_pinned).  Written on the PC and compile-checked only: no GPU ran this code.
namespace pfd = strata::prefill::pfdisp;

namespace {

struct PfDispatchState {
    pfd::Dispatch d;
    std::atomic<bool> ready{false};   // set after the table was read / the auto pass ran: until then every call is legacy
    std::atomic<unsigned long long> n_dense{0}, n_library{0}, n_legacy{0};
};
PfDispatchState& pf_state() {
    static PfDispatchState* s = new PfDispatchState();   // leaked on purpose: the exit line runs from an atexit hook
    return *s;
}
std::once_flag g_pf_once;

void pf_exit_line() {
    const PfDispatchState& g = pf_state();
    std::fprintf(stderr, "prefill gemm: pf dispatch served: dense=%llu library=%llu legacy=%llu (calls the dispatch decided; legacy = not decided by it)\n",
                 g.n_dense.load(), g.n_library.load(), g.n_legacy.load());
}

// Candidate 0 = the library as the engine serves this shape today (try_hipblaslt: tuning table, T5 autotune, heuristic; hipBLASEx when it refuses),
// candidate 1 = our dense kernel.  The base class supplies the operands, the hipBLASEx reference, the accuracy gate and the timing.
struct PfDenseBackend final : LtAutotuneBackend {
    using LtAutotuneBackend::LtAutotuneBackend;
    bool candidates(const hla::AutoShape& s, int, std::vector<hla::AutoCand>& out, std::string&) override {
        cur = s;
        algos.clear();
        hla::AutoCand lib;
        lib.solution_id = -1;
        lib.name = "library as served";
        hla::AutoCand dense;
        dense.solution_id = -2;
        dense.name = s.type == hla::InputType::bf16 ? "pfg:bk64_bf16" : "pfg:f16";
        out = {lib, dense};
        return true;
    }
    bool run_lt(size_t i, int r, float* out) override {
        const uint16_t* xr = x[(size_t) r];
        const uint16_t* wr = w[(size_t) r];
        if (i == 0) return try_hipblaslt(&st, cur.type, xr, wr, out, cur.t, cur.n, cur.k, cur.ldy, 0.0f, stream) || run_ref(r, out);
        return cur.type == hla::InputType::bf16
                   ? strata_pf_gemm_bf16_ld(xr, cur.k, wr, cur.k, out, cur.t, cur.n, cur.k, cur.ldy, 0.0f, stream)
                   : strata_pf_gemm_f16(xr, wr, out, cur.t, cur.n, cur.k, cur.ldy, 0.0f, stream);
    }
};

// The auto pass: the shapes of the seed list that no loaded row covers, timed library-as-served against our kernel.  Returns the fresh rows.
std::vector<pfd::Row> pf_dispatch_auto(HipLtState& st, void* stream, void* blas, const pfd::Switches& sw, bool hcd_on, const std::vector<pfd::Row>& loaded,
                                       pfd::PfAutoSummary& sum) {
    const auto t_start = std::chrono::steady_clock::now();
    std::vector<pfd::Row> fresh;
    if (stream != nullptr) {
        hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing((hipStream_t) stream, &cs) == hipSuccess && cs != hipStreamCaptureStatusNone) {
            std::fprintf(stderr, "prefill gemm: pf dispatch auto: the stream is inside a graph capture: not timing (never inside a capture)\n");
            return fresh;
        }
    }
    const hla::AutotuneSwitches at = hla::AutotuneSwitches::from_env(hla::process_env());   // budget and scratch cap are shared with the T5 autotune switches
    size_t free_b = 0, total_b = 0;
    if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) {
        (void) hipGetLastError();
        free_b = 0;
    }
    const uint64_t arena_cap = std::min<uint64_t>(at.max_bytes, (uint64_t) free_b / 2);
    const pfd::AutoPlan plan = pfd::plan_auto(hla::builtin_seed_shapes(), loaded, sw.bf16, hcd_on, arena_cap);
    for (const auto& s : plan.shapes_skipped_memory)
        std::fprintf(stderr, "prefill gemm: pf dispatch auto: skipped %s: needs %llu MiB of scratch (raise STRATA_HIPBLASLT_AUTOTUNE_MAX_MIB, now %llu MiB)\n",
                     hla::shape_text(s).c_str(), (unsigned long long) (s.min_bytes() >> 20), (unsigned long long) (arena_cap >> 20));
    if (!plan.shapes.empty()) {
        uint64_t need = 0;
        for (const auto& s : plan.shapes) need = std::max<uint64_t>(need, std::min<uint64_t>(arena_cap, s.min_bytes() + 3ull * s.set_bytes()));
        void* arena = nullptr;
        if (hipMalloc(&arena, (size_t) need) != hipSuccess) {
            (void) hipGetLastError();
            std::fprintf(stderr, "prefill gemm: pf dispatch auto: cannot allocate %llu MiB of scratch; not timing\n", (unsigned long long) (need >> 20));
        } else {
            PfDenseBackend backend(st, (hipStream_t) stream, (cublasHandle_t) blas, (char*) arena, (size_t) need);
            hla::AutotuneConfig cfg;
            cfg.top_n = 2;
            cfg.budget_s = at.budget_s;
            cfg.margin_pct = sw.margin_pct;
            const auto clock_now = [t_start] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count(); };
            const hla::AutotuneRun run = hla::run_autotune(plan.shapes, backend, cfg, clock_now, [&](const hla::AutoResult& r) {
                pfd::Row row;
                const bool have = pfd::row_of(r, r.shape.type == hla::InputType::bf16 ? "pfg:bk64_bf16" : "pfg:f16", row);
                std::fprintf(stderr, "prefill gemm: %s\n", pfd::decision_line(r, have ? &row : nullptr).c_str());
                if (have) {
                    pf_state().d.put(row);   // later shapes of the pass and every call after it see it
                    fresh.push_back(row);
                    (row.choice == pfd::Choice::Dense ? sum.dense : sum.library) += 1;
                } else {
                    ++sum.no_result;
                }
            });
            (void) run;
            (void) hipStreamSynchronize((hipStream_t) stream);
            (void) hipFree(arena);
        }
    }
    sum.plan = plan;
    sum.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    return fresh;
}

}  // namespace

// Called at both Gemm init points after the T5 autotune (once per process; the first Gemm's card and stream time the shapes).
void pf_dispatch_at_init(void* opaque_state, void* stream, void* blas) {
    std::call_once(g_pf_once, [&] {
        // (the names are read with literal getenv calls so the settings register scan sees them)
        const pfd::Switches sw = pfd::Switches::from_env([](const char* n) -> const char* {
            if (std::strcmp(n, "STRATA_PF_DISPATCH") == 0) return std::getenv("STRATA_PF_DISPATCH");
            if (std::strcmp(n, "STRATA_PF_DISPATCH_TABLE") == 0) return std::getenv("STRATA_PF_DISPATCH_TABLE");
            if (std::strcmp(n, "STRATA_PF_DISPATCH_MARGIN_PCT") == 0) return std::getenv("STRATA_PF_DISPATCH_MARGIN_PCT");
            if (std::strcmp(n, "STRATA_PF_DISPATCH_BF16") == 0) return std::getenv("STRATA_PF_DISPATCH_BF16");
            return nullptr;
        });
        if (!sw.note.empty()) std::fprintf(stderr, "prefill gemm: pf dispatch: %s\n", sw.note.c_str());
        if (!sw.on()) return;
        auto* st = static_cast<HipLtState*>(opaque_state);
        if (st == nullptr) {
            std::fprintf(stderr, "prefill gemm: pf dispatch: no hipBLASLt state in this process (the library side does not exist): the dispatch stays off\n");
            return;
        }
        const char* hcd = std::getenv("STRATA_HCD_EXACT");   // as prefill.cpp reads it: a leading '1'
        const bool hcd_on = hcd != nullptr && hcd[0] == '1';
        PfDispatchState& g = pf_state();
        g.d.configure(sw, hcd_on);
        const pfd::TableKey key{st->arch, st->version};
        std::vector<pfd::Row> rows;
        pfd::TableReport rep;
        bool file_read = false;
        if (!sw.table.empty()) {
            std::ifstream in(sw.table, std::ios::binary);
            if (in) {
                std::ostringstream os;
                os << in.rdbuf();
                file_read = true;
                (void) pfd::parse_table(os.str(), key, sw.bf16, hcd_on, rows, rep);
            } else if (sw.mode == pfd::Mode::Table) {
                std::fprintf(stderr, "prefill gemm: pf dispatch: cannot open STRATA_PF_DISPATCH_TABLE=%s: no row, the legacy dispatch order stands\n", sw.table.c_str());
            }
        }
        for (const pfd::Row& r : rows) g.d.put(r);
        std::fprintf(stderr, "prefill gemm: %s\n", pfd::report_line(sw, sw.table, key, rep, file_read).c_str());
        if (sw.mode == pfd::Mode::Auto) {
            std::fprintf(stderr, "prefill gemm: pf dispatch auto: on (E1: our kernel sums in another order than the library; a shape moves only when it is faster by more than %.1f%%)\n",
                         sw.margin_pct);
            pfd::PfAutoSummary sum;
            const std::vector<pfd::Row> fresh = pf_dispatch_auto(*st, stream, blas, sw, hcd_on, rows, sum);
            bool written = false;
            if (!sw.table.empty() && !fresh.empty()) {
                const std::string src = rep.source.empty() || rep.source == "auto" ? "auto" : rep.source + "+auto";
                std::string err;
                if (pfd::write_file(sw.table, pfd::format_table(key, src.c_str(), pfd::merge_rows(rows, fresh)), st->table_path, err)) {
                    written = true;
                } else {
                    std::fprintf(stderr, "prefill gemm: pf dispatch auto: file not written: %s\n", err.c_str());
                }
            }
            std::fprintf(stderr, "prefill gemm: %s\n", pfd::auto_line(sum.plan, sum.dense, sum.library, sum.no_result, written, sum.seconds).c_str());
        }
        g.ready.store(true, std::memory_order_release);
        std::atexit(pf_exit_line);
    });
}

// The route of one call (Gemm::f16 / Gemm::bf16).  One atomic load and a return while the dispatch is off.
int pf_dispatch_route(bool bf16, int64_t t, int64_t n, int64_t k, int64_t ldy, int64_t ldx, float beta) {
    PfDispatchState& g = pf_state();
    if (!g.ready.load(std::memory_order_acquire)) return kPfLegacy;
    switch (g.d.route(bf16 ? hla::InputType::bf16 : hla::InputType::f16, t, n, k, ldy, ldx, beta)) {
        case pfd::Route::Dense: g.n_dense.fetch_add(1, std::memory_order_relaxed); return kPfDense;
        case pfd::Route::Library: g.n_library.fetch_add(1, std::memory_order_relaxed); return kPfLibrary;
        default: g.n_legacy.fetch_add(1, std::memory_order_relaxed); return kPfLegacy;
    }
}
#else
// A build without hipBLASLt has no library side: the dual dispatch does not exist there.
static inline void pf_dispatch_at_init(void*, void*, void*) {}
static inline int pf_dispatch_route(bool, int64_t, int64_t, int64_t, int64_t, int64_t, float) { return kPfLegacy; }
#endif

#if defined(__HIPCC__) && defined(STRATA_ROCBLAS_AVAILABLE)
// The rocBLAS solution table of f16_inplace (STRATA_ROCBLAS_TUNING: a table file, or a directory holding
// <arch>-rocblas-<version>.txt for this card and rocBLAS build; src/prefill/rocblas_tuning.hpp).  rocBLAS's own
// pick for some shapes is up to 6x slower than the best kernel it holds for them (gfx1030: tools/hip/tune_rocblas.cpp).
struct RocBlasState {
    rocblas_handle handle = nullptr;
    strata::prefill::rocblas_tuning::Table table;
    struct Pick { bool tuned = false; int solution = 0; int refusals = 0; };
    std::map<std::tuple<int, int, int, int>, Pick> cache;   // (T, N, K, ldy) -> the solution to run, or the default
    uint64_t tuned_launches = 0;
    uint64_t fallbacks = 0;

    ~RocBlasState() {
        if (std::getenv("STRATA_ROCBLAS_VERBOSE")) {
            std::fprintf(stderr, "prefill gemm: rocBLAS tuning summary tuned_launches=%llu fallbacks=%llu\n",
                         (unsigned long long) tuned_launches, (unsigned long long) fallbacks);
        }
        if (handle) rocblas_destroy_handle(handle);
    }
};

std::unique_ptr<RocBlasState> create_rocblas_state(void* stream) {
    const char* path = std::getenv("STRATA_ROCBLAS_TUNING");
    if (!path || !*path) return nullptr;
    auto state = std::make_unique<RocBlasState>();
    if (rocblas_create_handle(&state->handle) != rocblas_status_success) {
        std::fprintf(stderr, "prefill gemm: rocBLAS handle creation failed; its default kernels run\n");
        return nullptr;
    }
    rocblas_set_stream(state->handle, (hipStream_t) stream);
    char version[128] = {0};
    if (rocblas_get_version_string(version, sizeof version) != rocblas_status_success) {
        std::fprintf(stderr, "prefill gemm: rocBLAS version query failed; its default kernels run\n");
        return nullptr;
    }
    int device = 0;
    hipDeviceProp_t properties{};
    if (hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties(&properties, device) != hipSuccess) {
        std::fprintf(stderr, "prefill gemm: HIP device query failed; rocBLAS's default kernels run\n");
        return nullptr;
    }
    std::string arch(properties.gcnArchName);
    if (const auto suffix = arch.find(':'); suffix != std::string::npos) arch.resize(suffix);
    std::filesystem::path file(path);
    std::error_code ec;
    if (std::filesystem::is_directory(file, ec)) {
        // the table of this card and this rocBLAS build (its version string, trailing dots dropped)
        std::string tag(version);
        while (!tag.empty() && tag.back() == '.') tag.pop_back();
        file /= arch + "-rocblas-" + tag + ".txt";
    }
    // The community-made tables (strata/core/amd_community.hpp) load only with STRATA_AMD_COMMUNITY_TUNING on (the default).
    if (!strata::amd_community::rocblas_table_allowed(arch, version)) {
        std::fprintf(stderr, "prefill gemm: the rocBLAS table for %s / %s is community-made and STRATA_AMD_COMMUNITY_TUNING=0; "
                             "rocBLAS's default kernels run\n", arch.c_str(), version);
        return nullptr;
    }
    std::string error;
    if (!state->table.load(file.string(), arch, version, error)) {
        std::fprintf(stderr, "prefill gemm: %s (%s); rocBLAS's default kernels run\n", error.c_str(),
                     file.string().c_str());
        return nullptr;
    }
    // rocBLAS loads its kernel library on the first product through a handle; a solution-index call before that
    // fails (rocblas_status_internal_error) although the index is valid.  One tiny default product opens it.
    {
        uint16_t* tiny = nullptr;
        if (hipMalloc(&tiny, 4 * 64 * 64 * 2) == hipSuccess) {
            const float one = 1.0f, zero = 0.0f;
            (void) rocblas_gemm_ex(state->handle, rocblas_operation_transpose, rocblas_operation_none, 64, 64, 64, &one,
                                   tiny, rocblas_datatype_f16_r, 64, tiny + 64 * 64, rocblas_datatype_f16_r, 64, &zero,
                                   tiny + 2 * 64 * 64, rocblas_datatype_f16_r, 128, tiny + 2 * 64 * 64,
                                   rocblas_datatype_f16_r, 128, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
            (void) hipStreamSynchronize((hipStream_t) stream);
            (void) hipFree(tiny);
        }
    }
    size_t tuned_rows = 0;
    for (const auto& row : state->table.rows()) tuned_rows += row.tuned ? 1 : 0;
    std::fprintf(stderr, "prefill gemm: rocBLAS tuning enabled (%zu rows, %zu with a solution, %s, rocBLAS %s)\n",
                 state->table.rows().size(), tuned_rows, arch.c_str(), version);
    return state;
}

// Gemm::f16_inplace's product through the table's solution for its shape.  False when the shape has no row, or the
// launch was refused (then the default kernel runs, and for that shape from now on).
bool try_rocblas_f16o(void* opaque_state, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N,
                      int64_t K, int64_t ldy) {
    auto* state = static_cast<RocBlasState*>(opaque_state);
    if (!state || T <= 0 || N <= 0 || K <= 0 || T > INT_MAX || N > INT_MAX || K > INT_MAX || ldy > INT_MAX / 2) return false;
    const auto key = std::make_tuple((int) T, (int) N, (int) K, (int) ldy);
    auto it = state->cache.find(key);
    if (it == state->cache.end()) {
        RocBlasState::Pick pick;
        if (const auto* row = state->table.closest((int) N, (int) K, (int) ldy, (int) T); row && row->tuned) {
            pick.tuned = true;
            pick.solution = row->solution;
        }
        if (std::getenv("STRATA_ROCBLAS_VERBOSE")) {
            if (pick.tuned)
                std::fprintf(stderr, "prefill gemm: rocBLAS solution %d for T=%lld N=%lld K=%lld ldy=%lld\n",
                             pick.solution, (long long) T, (long long) N, (long long) K, (long long) ldy);
            else
                std::fprintf(stderr, "prefill gemm: rocBLAS default kernel; no row for T=%lld N=%lld K=%lld ldy=%lld\n",
                             (long long) T, (long long) N, (long long) K, (long long) ldy);
        }
        it = state->cache.emplace(key, pick).first;
    }
    if (!it->second.tuned) return false;
    const float one = 1.0f, zero = 0.0f;
    const rocblas_status status = rocblas_gemm_ex(
        state->handle, rocblas_operation_transpose, rocblas_operation_none, (int) N, (int) T, (int) K, &one, W,
        rocblas_datatype_f16_r, (int) K, X, rocblas_datatype_f16_r, (int) K, &zero, Y, rocblas_datatype_f16_r,
        (int) (2 * ldy), Y, rocblas_datatype_f16_r, (int) (2 * ldy), rocblas_datatype_f32_r,
        rocblas_gemm_algo_solution_index, it->second.solution, 0);
    if (status == rocblas_status_success) {
        ++state->tuned_launches;
        return true;
    }
    // A refusal writes nothing (the default kernel runs now).  The first one can be rocBLAS still setting up for the
    // kernel (its device workspace: seen as invalid_value once, success after); a solution refused three times is
    // dropped for this shape.
    ++state->fallbacks;
    if (++it->second.refusals >= 3) {
        std::fprintf(stderr, "prefill gemm: rocBLAS solution %d refused (status %d) for T=%lld N=%lld K=%lld ldy=%lld "
                             "three times; the default kernel runs for this shape\n", it->second.solution, (int) status,
                     (long long) T, (long long) N, (long long) K, (long long) ldy);
        it->second.tuned = false;
    } else if (std::getenv("STRATA_ROCBLAS_VERBOSE")) {
        std::fprintf(stderr, "prefill gemm: rocBLAS solution %d refused (status %d) for T=%lld N=%lld K=%lld ldy=%lld; "
                             "the default kernel this time\n", it->second.solution, (int) status, (long long) T,
                     (long long) N, (long long) K, (long long) ldy);
    }
    return false;
}
#endif

}  // namespace

bool prompt_f16() {
#if defined(__HIPCC__)
    constexpr int kMaxDev = 64;
    static std::atomic<int8_t> cached[kMaxDev] = {};   // 0 unknown, 1 off, 2 on
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kMaxDev) { (void) hipGetLastError(); return false; }
    if (const int8_t c = cached[dev].load(std::memory_order_relaxed)) return c == 2;
    // (#835) STRATA_HIP_PROMPT_F16=1 turns it on.  It changes the prompt path's numbers (an FP16 rounding of each 16-bit GEMM's output), so a card
    // gets it unasked only where it was measured: the Radeon 780M (gfx1103, integrated, Linux) and the discrete RX 6000 cards (gfx1030 / 1031 / 1032, #5151;
    // strata::core::prompt_f16_resolve), where =0 is the way back.
    const char* e = std::getenv("STRATA_HIP_PROMPT_F16");
    hipDeviceProp_t p{};
    if (hipGetDeviceProperties(&p, dev) != hipSuccess) { (void) hipGetLastError(); p.gcnArchName[0] = 0; p.integrated = 0; }
#if defined(_WIN32)
    constexpr bool kWin = true;
#else
    constexpr bool kWin = false;
#endif
    const bool on = strata::core::prompt_f16_resolve(e, p.gcnArchName, p.integrated != 0, kWin);
    if (on && e != nullptr) std::fprintf(stderr, "strata prefill: HIP device %d%s%s - STRATA_HIP_PROMPT_F16=1: the prompt's 16-bit GEMMs run FP16 in and out "
                                 "(rocBLAS is tuned only for that on gfx103x; not bit-identical to the default)%s",
                         dev, p.gcnArchName[0] ? " " : "", p.gcnArchName, "\n");
    else if (on && std::strncmp(p.gcnArchName, "gfx103", 6) == 0)
        std::fprintf(stderr, "strata prefill: HIP device %d %s - the prompt's 16-bit GEMMs run FP16 in and out by default here (rocBLAS is tuned for that on "
                             "gfx103x; STRATA_HIP_PROMPT_F16=0 keeps the old route)%s", dev, p.gcnArchName, "\n");
    // (#5151: the start-up tip that asked gfx103x owners to set STRATA_HIP_PROMPT_F16=1 is gone: users never set variables.  On a discrete RX 6000 card the
    // FP16 route is the default now (prompt_f16_resolve): against the exact FP32 products it is no further from exact than the old route and 11-14 % faster.)
    cached[dev].store(on ? 2 : 1, std::memory_order_relaxed);
    return on;
#else
    return false;
#endif
}

// A padded X (ldx > K) no kernel took: its rows copied to a contiguous FP16 buffer of stride K.  Grown, never shrunk
// (one buffer per Gemm; a padded X only arrives from STRATA_PF_PAD's producers).  One 2-D copy: the same values, and
// the ordinary paths below then read them exactly as if the producer had written them unpadded.
const uint16_t* Gemm::unpad_x(const uint16_t* X, int64_t T, int64_t K, int64_t ldx) {
    if (X == nullptr || T <= 0 || K <= 0 || ldx <= K) return nullptr;
    const int64_t need = T * K;
    if (need > unpadded_x_elems_) {
        if (unpadded_x_ != nullptr) { cudaFree(unpadded_x_); unpadded_x_ = nullptr; unpadded_x_elems_ = 0; }
        void* p = nullptr;
        if (cudaMalloc(&p, (size_t) need * sizeof(uint16_t)) != cudaSuccess) { cudaGetLastError(); return nullptr; }
        unpadded_x_ = (uint16_t*) p;
        unpadded_x_elems_ = need;
    }
    if (cudaMemcpy2DAsync(unpadded_x_, (size_t) K * sizeof(uint16_t), X, (size_t) ldx * sizeof(uint16_t),
                          (size_t) K * sizeof(uint16_t), (size_t) T, cudaMemcpyDeviceToDevice,
                          (cudaStream_t) stream_) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    return unpadded_x_;
}

bool gemm_dequant_side() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool on = [] { const char* v = std::getenv("STRATA_DEQUANT_SIDE"); return v && v[0] == '1'; }();
    return on;
#endif
}

Gemm::~Gemm() {
    for (W16Entry& e : w16_) if (e.d) (void) cudaFree(e.d);
    for (void* e : side_ready_)
        if (e) (void) cudaEventDestroy((cudaEvent_t) e);
    for (void* e : side_free_)
        if (e) (void) cudaEventDestroy((cudaEvent_t) e);
    if (side_stream_) (void) cudaStreamDestroy((cudaStream_t) side_stream_);
#if defined(STRATA_DENSE_MMQ_BUILD) && defined(__HIPCC__)   // dense MMQ (HIP, -DSTRATA_MMQ=ON): the owner re-decision of T-1942, 2026-12-07
    delete static_cast<strata::prefill::mmq::Context*>(mmq_ctx_);
    if (mmq_buf_) cudaFree(mmq_buf_);
#endif
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    delete static_cast<HipLtState*>(hipblaslt_state_);
#endif
#if defined(__HIPCC__) && defined(STRATA_ROCBLAS_AVAILABLE)
    delete static_cast<RocBlasState*>(rocblas_state_);
#endif
#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)
    delete static_cast<strata::prefill::mxfp8::State*>(mxfp8_state_);
#endif
    if (handle_) cublasDestroy((cublasHandle_t) handle_);
    if (tc_w_) cudaFree(tc_w_);
    if (tc_x_) cudaFree(tc_x_);
    if (unpadded_x_) cudaFree(unpadded_x_);
    if (!external_) {
        if (scratch_) cudaFree(scratch_);
        if (workspace_) cudaFree(workspace_);
    }
}

bool Gemm::init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                         std::string& err) {
    cublasHandle_t h = nullptr;
    if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    external_ = true;
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    workspace_ = workspace;
    ws_bytes_ = ws_bytes;
    note(cublasSetWorkspace(h, workspace_, ws_bytes), "cublasSetWorkspace");
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    hipblaslt_state_ = create_hipblaslt_state(workspace_, ws_bytes).release();
    hipblaslt_warm_at_init(hipblaslt_state_, stream);
    hipblaslt_autotune_at_init(hipblaslt_state_, stream, handle_);   // T5, default off
    pf_dispatch_at_init(hipblaslt_state_, stream, handle_);   // per-shape dual dispatch, default off
#endif
#if defined(__HIPCC__) && defined(STRATA_ROCBLAS_AVAILABLE)
    rocblas_state_ = create_rocblas_state(stream).release();
#endif
    return true;
}

void Gemm::rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes) {
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    workspace_ = workspace;
    ws_bytes_ = ws_bytes;
    cublasSetWorkspace((cublasHandle_t) handle_, workspace_, ws_bytes);
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    if (hipblaslt_state_) {
        auto* state = static_cast<HipLtState*>(hipblaslt_state_);
        state->workspace = workspace_;
        state->workspace_bytes = ws_bytes;
    }
#endif
#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)
    if (mxfp8_state_) {
        static_cast<strata::prefill::mxfp8::State*>(mxfp8_state_)->rebind_ws(workspace_, ws_bytes);
    }
#endif
}

bool Gemm::set_dequant_side(uint16_t* scratch2, std::string& err) {
    side_scratch_ = scratch2;
    side_cur_ = 0;
    if (scratch2 == nullptr) return true;
    if (side_stream_ == nullptr) {   // once: the stream and the four events outlive every rebind
        cudaStream_t s = nullptr;
        if (const cudaError_t e = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking); e != cudaSuccess) {
            err = std::string("prefill gemm: dequant side stream: ") + cudaGetErrorString(e);
            side_scratch_ = nullptr;
            return false;
        }
        side_stream_ = s;
        for (int i = 0; i < 2; ++i) {
            cudaEvent_t r = nullptr, f = nullptr;
            const bool made = cudaEventCreateWithFlags(&r, cudaEventDisableTiming) == cudaSuccess &&
                              cudaEventCreateWithFlags(&f, cudaEventDisableTiming) == cudaSuccess;
            side_ready_[i] = r;   // kept even on a failure: the destructor frees what was made
            side_free_[i] = f;
            if (!made) {
                err = "prefill gemm: dequant side events";
                side_scratch_ = nullptr;
                return false;
            }
        }
    }
    // both scratches are free once what the compute stream holds now is done (a rebind follows a stream sync, so
    // this is belt and braces; a wait on an event never recorded would pass anyway)
    for (int i = 0; i < 2; ++i)
        (void) cudaEventRecord((cudaEvent_t) side_free_[i], (cudaStream_t) stream_);
    return true;
}

bool Gemm::init(void* stream, int64_t scratch_elems, std::string& err) {
    // #240: every failure names the call and the real status, so "no VRAM" can be told from a broken install
    cublasHandle_t h = nullptr;
    if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    // A fixed workspace so the handle never allocates on the way (and graphs could capture it later).
    const size_t ws = 32u << 20;
    if (const cudaError_t e = cudaMalloc(&workspace_, ws); e != cudaSuccess) {
        err = std::string("prefill gemm: workspace of 32 MiB: ") + cudaGetErrorString(e);
        return false;
    }
    ws_bytes_ = ws;
    note(cublasSetWorkspace(h, workspace_, ws), "cublasSetWorkspace");
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    hipblaslt_state_ = create_hipblaslt_state(workspace_, ws).release();
    hipblaslt_warm_at_init(hipblaslt_state_, stream);
    hipblaslt_autotune_at_init(hipblaslt_state_, stream, handle_);   // T5, default off
    pf_dispatch_at_init(hipblaslt_state_, stream, handle_);   // per-shape dual dispatch, default off
#endif
#if defined(__HIPCC__) && defined(STRATA_ROCBLAS_AVAILABLE)
    rocblas_state_ = create_rocblas_state(stream).release();
#endif
    if (scratch_elems > 0) {
        if (const cudaError_t e = cudaMalloc((void**) &scratch_, (size_t) scratch_elems * 2); e != cudaSuccess) {
            err = "prefill gemm: dequant scratch of " + std::to_string(scratch_elems * 2 >> 20) + " MiB: " +
                  cudaGetErrorString(e);
            return false;
        }
    }
    scratch_elems_ = scratch_elems;
    return true;
}

#if !defined(__HIPCC__)
// ---- below sm_80: BF16 GEMMs without BF16 tensor cores (PR #655, #540, #395) ----------------------------------------
// Turing and Volta have no BF16 tensor cores: cublasGemmEx on CUDA_R_16BF inputs falls back to a SIMT fp32 kernel
// (magma_sgemmEx), a fifth of a 4K prompt on an RTX 2080 Ti (#655) and ~10% of a V100's prompt (#540).  BF16 -> FP16
// is exact for every value inside FP16's normal range (the 7-bit mantissa fits in 10 bits); weights and normalized
// activations sit there.  With the FP16 path, the weight is converted once per call and the activations in row
// slices, into the instance's own buffers, and the product runs as the FP16 GEMM (fp32 accumulate) on the tensor
// cores.  Finite values beyond FP16's range are clamped to +-65504 (#540) instead of becoming Inf.  A beta = 1
// product (STRATA_PREFILL_BF16X2's remainder, ~2^-9 of the original, deep in FP16's subnormal band) keeps cuBLAS.
//   Default: on for compute capability 7.0 - 7.4 (Volta: only the experimental STRATA_EXPERIMENTAL_SM60 build runs
//   there), OFF for 7.5 (RTX 20 in the ready-made engine: the sums round differently, so it is opt-in until it has
//   been gated).  STRATA_BF16_TC=1 / =0 turns it on / off on any 7.x card (=2, a test mode: on any card).
// Pascal (6.x) has no tensor cores and cuBLAS has no BF16 GEMM for it (#395, measured NOT_SUPPORTED on a P40): both
// operands are widened to fp32 by an exact shift and the product is cublasSgemm with the same fp32 accumulator.
namespace {
__global__ void bf16_to_f16_kernel(const uint16_t* __restrict__ in, __half* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float f = __uint_as_float((uint32_t) in[i] << 16);
        if (f > 65504.0f && !isinf(f)) f = 65504.0f;
        else if (f < -65504.0f && !isinf(f)) f = -65504.0f;
        out[i] = __float2half_rn(f);
    }
}
void bf16_to_f16(const uint16_t* in, uint16_t* out, int64_t n, cudaStream_t st) {
    if (n <= 0) return;
    bf16_to_f16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(in, reinterpret_cast<__half*>(out), n);
}
#if defined(STRATA_EXPERIMENTAL_SM60)   // Pascal runs only the experimental build
__global__ void bf16_to_f32_kernel(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __uint_as_float((uint32_t) in[i] << 16);
}
void bf16_to_f32(const uint16_t* in, float* out, int64_t n, cudaStream_t st) {
    if (n <= 0) return;
    bf16_to_f32_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(in, out, n);
}
#endif
// The current device's compute capability as 10 * major + minor, per device (a layer split can mix cards); 0: not
// known, read as "not an old card" so a failed query keeps the cuBLAS BF16 call.
int current_cc() {
    static std::atomic<int> cc[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    int v = cc[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        v = strata::cc_of(major, minor);
        cc[dev].store(v, std::memory_order_relaxed);
    }
    return v;
}
// 0: cuBLAS's BF16 GEMM, 1: through FP16 (tensor cores), 2: through FP32 (Pascal)
int bf16_path() {
    static const int forced = [] {
        const char* v = std::getenv("STRATA_BF16_TC");
        return v != nullptr && v[0] != '\0' ? std::atoi(v) : -1;
    }();
    const int cc = current_cc();
    if (forced == 2 && cc > 0) return 1;   // a test mode: the FP16 path on any card (gemm_bf16_parity on sm_80+)
    if (cc <= 0 || cc >= 80) return 0;
    if (cc < 70) return 2;
    if (forced >= 0) return forced != 0 ? 1 : 0;
    return cc < 75 ? 1 : 0;
}
bool grow(uint16_t*& p, int64_t& have, int64_t want) {   // `have`, `want`: 2-byte elements
    if (have >= want) return true;
    if (p) cudaFree(p);
    p = nullptr;
    have = 0;
    if (cudaMalloc((void**) &p, (size_t) want * 2) != cudaSuccess) { cudaGetLastError(); p = nullptr; return false; }
    have = want;
    return true;
}
constexpr int64_t kXSliceElems = 16ll << 20;   // 32 MiB of FP16 activations per slice (64 MiB as fp32)

#if defined(STRATA_EXPERIMENTAL_SM60)
// ---- Pascal, opt-in (STRATA_DENSE_F32=1): the dense projections' FP16-operand GEMMs as cublasSgemm ----------------
// Measured on a Tesla P40 (sm_61) with cuBLAS 12.4.5.8 (bench/results/2026-10-12-p40-sm61-kernels).  For FP16
// operands with FP32 sums cuBLAS has two Maxwell kernels there, maxwell_sgemm_fp16_64x64 and _32x128, and picks the
// slow one for most chunk sizes: the 10240 x 2560 qkv projection runs at 7.6 TFLOPS for T 7030-7040 and at 4.3 from
// T 7041 (49 -> 85 ms), and at 4.3-4.6 for two thirds of the T between 256 and 8192; the 12288-row query projection
// likewise.  A 7K-token prompt reads in 16.3 or 19.5 s by its token count.  cublasSgemm on FP32 copies
// (maxwell_sgemm_128x64) runs at 8.4-9.8 TFLOPS for every T from 512 (6.7+ from 256).  The copies are exact
// (FP16 -> FP32), and for the shapes and sizes taken here the two kernels add every output's products in the same
// order: the result is bitwise the cuBLAS FP16 call's (gemm_f32_parity: 5,201 chunk sizes on a P40 with cuBLAS 12.4, a
// measurement of this library, not a guarantee of cuBLAS's; below the sizes taken here - T under
// ~144 at 6144+ rows, under ~408 at 2560 rows - cuBLAS switches one of them to another kernel family and the bits
// differ, so those keep the FP16 call).  The weight goes through the BF16 path's conversion buffer (126 MiB for the
// largest, 21 MiB more than that path's own), the activations through its slices.
// Opt-in, and on Pascal (compute capability 6.x) only: the equality belongs to the cuBLAS build, so run
// gemm_f32_parity with yours before turning it on; newer cards have tensor cores for the FP16 call.
__global__ void f16_to_f32_kernel(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(__ushort_as_half(in[i]));
}
void f16_to_f32(const uint16_t* in, float* out, int64_t n, cudaStream_t st) {
    if (n <= 0) return;
    f16_to_f32_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(in, out, n);
}
int g_dense_f32 = -1;   // gemm_set_dense_f32 (the parity test: 0 / 1 on any card); -1 = STRATA_DENSE_F32
bool dense_f32_on() {
    static const bool env = [] {
        const char* v = std::getenv("STRATA_DENSE_F32");
        return v != nullptr && std::atoi(v) != 0;
    }();
    if (g_dense_f32 >= 0) return g_dense_f32 != 0;
    if (!env) return false;
    const int cc = current_cc();
    return cc >= 60 && cc < 70;
}
// The smallest T taken for a weight of N rows and K columns (0: never): the measured shapes only - the 2560-column
// qkv (10240 rows), query (12288) and gate (6144) projections and the 2560-row output projections (6144 and 4096
// columns), each from a T where the FP32 route (its conversions included) is the faster one or within ~7% of the FP16
// call (the gate projection below ~1300 tokens, the 4096-column output projection near 4096) and well above the T
// where the two stop agreeing bitwise.  Every other shape (a row slice of a weight too) keeps the FP16 call.
int64_t dense_f32_min_t(int64_t N, int64_t K) {
    if (K == 2560 && (N == 10240 || N == 12288)) return 256;
    if (K == 2560 && N == 6144) return 512;
    if (N == 2560 && (K == 6144 || K == 4096)) return 4096;
    return 0;
}
#endif
}  // namespace
#endif
#if !defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60)
void gemm_set_dense_f32(int mode) { g_dense_f32 = mode; }
#else
void gemm_set_dense_f32(int) {}
#endif
bool Gemm::bf16_hcd_exact(const uint16_t* X, int64_t ldx, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K) {
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    static std::atomic<bool> told{false};
    if (!hipblaslt_state_ || N != 320 || K != 10240 || T < 1) {
        if (N == 320 && K == 10240 && !told.exchange(true))
            std::fprintf(stderr, "strata: STRATA_HCD_EXACT: no hipBLASLt tuning table is loaded, so the exact kernel has nothing to match: "
                                 "the hyper-connection down projection stays on hipBLAS\n");
        return false;
    }
    // The kernel copies hipBLASLt solution 1176 / 1177's summation order, which is only true of the library build the
    // table was calibrated with: take it only when the table makes hipBLASLt pick one of those two for this T.
    const int id = hipblaslt_solution_for(hipblaslt_state_, strata::prefill::hipblaslt::InputType::bf16, T, N, K, N, 0.0f);
    if (id != 1176 && id != 1177) {
        if (T >= 4096 && !told.exchange(true))   // (a short chunk may legitimately get another solution: not worth a line)
            std::fprintf(stderr, "strata: STRATA_HCD_EXACT: the tuning table gives the hyper-connection down projection (N 320, K 10240) "
                                 "solution %d at T %lld, not 1176 / 1177: hipBLASLt runs it (a changed table or library; "
                                 "tools/hip/gfx1151-hipblaslt-100401.txt is the one measured)\n",
                         id, (long long) T);
        return false;
    }
    return strata::dispatch::served_if("pf.hcdown.exact", strata_pf_hcdown_exact_bf16(X, ldx, W, Y, T, N, K, stream_));
#else
    (void) X; (void) ldx; (void) W; (void) Y; (void) T; (void) N; (void) K;
    return false;
#endif
}

#if defined(__HIPCC__)
// ---- RDNA2 (gfx103x): the prompt path's GEMMs as FP32 SGEMMs ------------------------------------------------------
// The GEMMs here take 16-bit inputs (FP16 or BF16) and write FP32 (rocBLAS's "HS" / "BS" types).  The rocBLAS the engine
// ships has tuned gfx1030 kernels for FP16 -> FP16 ("HH"), int8 and FP32 -> FP32 ("SS") only: every 16-bit-input,
// FP32-output GEMM runs a "fallback" kernel at ~5 TFLOPS.  Measured on an RX 6800 (ROCm 10.2.0a20260930) with the
// engine's exact calls (opA = T, opB = N, fp32 compute): at the Coder's prompt shapes the FP16 GEMMs of one fresh
// 12K-token prompt take 14.1 s, the same GEMMs as SGEMM on widened copies 4.7 s including the widening (e.g.
// N 10240 x T 8192 x K 2560: 86.7 -> 27.7 ms); the BF16 hyper-connection GEMMs 10.9 -> 7.5 ms (N 320, K 10240).
// Widening FP16 / BF16 to FP32 is exact and SGEMM accumulates in FP32 like the native call, so the products are the
// same up to summation order.  The weight is widened once per call, the activations in slices of up to 128 MiB of
// FP32 (an 8,192-token chunk at K = 2560 is one slice).  Small N (< 64: routers, gates) keeps the native call:
// there the widening costs more than the GEMM gains.  If the FP32 buffers cannot be allocated, the native call runs.
//   OPT-IN here: STRATA_RDNA2_SGEMM=1 turns it on for gfx103x devices (other cards keep the native call, also in a
//   mixed layer split); =all turns it on for every AMD card (A/B arms, tests); unset or 0 is the native path.  The
//   author ran it as the gfx103x default (RX 6800 343 -> 534 tok/s); it is not bit-identical to the native call.
namespace {
__global__ void rdna2_bf16_to_f32_kernel(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __uint_as_float((uint32_t) in[i] << 16);
}
__global__ void rdna2_f16_to_f32_kernel(const __half* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(in[i]);
}
void rdna2_widen(const uint16_t* in, float* out, int64_t n, bool bf16, cudaStream_t st) {
    if (n <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256);
    if (bf16) rdna2_bf16_to_f32_kernel<<<blocks, 256, 0, st>>>(in, out, n);
    else rdna2_f16_to_f32_kernel<<<blocks, 256, 0, st>>>(reinterpret_cast<const __half*>(in), out, n);
}
// whether this GEMM runs as an SGEMM (see above)
bool rdna2_sgemm_on(int64_t N) {
    static const int mode = [] {   // 0 off (unset), 1 gfx103x devices, 2 every AMD device
        const char* v = std::getenv("STRATA_RDNA2_SGEMM");
        if (v == nullptr || v[0] == '\0') return 0;
        if (std::strcmp(v, "all") == 0) return 2;
        return std::atoi(v) > 0 ? 1 : 0;
    }();
    if (mode == 0 || N < 64) return false;
    if (mode == 2) return true;
    static std::atomic<int> arch[64] = {};   // per device: 0 not known, 1 gfx103x, 2 another architecture
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) { (void) hipGetLastError(); return false; }
    int v = arch[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) { (void) hipGetLastError(); return false; }
        v = std::strncmp(prop.gcnArchName, "gfx103", 6) == 0 ? 1 : 2;
        arch[dev].store(v, std::memory_order_relaxed);
    }
    return v == 1;
}
// `have`, `want`: FP32 elements (the buffers are the instance's 2-byte tc_ buffers, sized in 2-byte elements)
bool rdna2_grow(uint16_t*& p, int64_t& have_u16, int64_t want_f32) {
    const int64_t want = 2 * want_f32;
    if (have_u16 >= want) return true;
    if (p) cudaFree(p);
    p = nullptr;
    have_u16 = 0;
    if (cudaMalloc((void**) &p, (size_t) want * 2) != cudaSuccess) { (void) cudaGetLastError(); p = nullptr; return false; }
    have_u16 = want;
    return true;
}
constexpr int64_t kRdna2SliceF32 = 32ll << 20;   // 128 MiB of FP32 activations per slice
}  // namespace

// Y^T[N, T] (+)= W[N, K] . X^T[K, T] as SGEMMs on FP32 copies; false: not this card / shape, or no buffers (the caller
// runs its native GEMM, nothing was written)
bool Gemm::rdna2_sgemm(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                       float beta, bool bf16) {
    if (K <= 0 || !rdna2_sgemm_on(N)) return false;
    const int64_t rows = std::max<int64_t>(1, std::min<int64_t>(T, kRdna2SliceF32 / K));
    // growing frees a buffer an earlier GEMM on this stream may still read (as the sm_60 FP32 route does)
    if (tc_w_elems_ < 2 * N * K || tc_x_elems_ < 2 * rows * K) (void) hipStreamSynchronize((hipStream_t) stream_);
    if (!rdna2_grow(tc_w_, tc_w_elems_, N * K) || !rdna2_grow(tc_x_, tc_x_elems_, rows * K)) return false;
    float* const wf = reinterpret_cast<float*>(tc_w_);
    float* const xf = reinterpret_cast<float*>(tc_x_);
    const float alpha = 1.0f;
    rdna2_widen(W, wf, N * K, bf16, (cudaStream_t) stream_);
    for (int64_t t0 = 0; t0 < T; t0 += rows) {
        const int64_t n = std::min<int64_t>(rows, T - t0);
        rdna2_widen(X + t0 * K, xf, n * K, bf16, (cudaStream_t) stream_);
        // every slice is a disjoint block of Y, so each gets the caller's beta
        ck(hipblasSgemm((hipblasHandle_t) handle_, HIPBLAS_OP_T, HIPBLAS_OP_N, (int) N, (int) n, (int) K, &alpha, wf,
                        (int) K, xf, (int) K, &beta, Y + t0 * ldy, (int) ldy),
           "hipblasSgemm (RDNA2)");
    }
    return true;
}
#endif

bool Gemm::bf16_converts_x() const {
#if defined(__HIPCC__) || defined(STRATA_EXPERIMENTAL_SM60)
    return false;
#else
    return bf16_path() == 1;
#endif
}
__global__ void f16_to_bf16_kernel(const __half* __restrict__ in, uint16_t* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (uint16_t) (__float_as_uint(__half2float(in[i])) >> 16);   // exact: the value was a BF16
}
void Gemm::bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                float beta, int64_t ldx, bool x_f16) {
    const bool want_f16 = keep_f16_;   // STRATA_HC_GATED16: this call only
    keep_f16_ = false;
    kept_f16_ = false;
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    if (ldx <= K) ldx = 0;
#ifdef STRATA_USE_HIP
    // #313 (opt-in STRATA_WMMA_GEMM=1; STRATA_WMMA_BF16=0 excludes bf16): RDNA3 / RDNA3.5 WMMA dense GEMM, before
    // hipBLASLt; it returns false for shapes it does not take (and off gfx11) and this falls through
    static const bool wmma_on = [] { const char* v = std::getenv("STRATA_WMMA_GEMM"); return v && v[0] != 0 && v[0] != '0'; }();
    static const bool bf16_on = [] { const char* v = std::getenv("STRATA_WMMA_BF16"); return !v || (v[0] != 0 && v[0] != '0'); }();
    if (wmma_on && bf16_on && ldx == 0 && T >= 16 && (beta == 0.0f || beta == 1.0f) &&
        strata::dispatch::served_if("pf.gemm.bf16.wmma", strata_wmma_gemm_bf16(X, W, Y, T, N, K, ldy, beta, stream_))) {
        return;
    }
#endif
#if defined(__HIPCC__)
    if (f16_io_) {   // X is the FP16 image (set_act_f16); W goes through the dequantization scratch as FP16
        strata::dispatch::served("pf.gemm.bf16.f16_io");
        // the only accumulating BF16 product is the BF16X2 low part, which bf16x2_mode() turns off with this path
        if (beta != 0.0f) { std::fprintf(stderr, "prefill gemm: an accumulating BF16 GEMM on the FP16 prompt path\n"); std::exit(1); }
        const int64_t rows = std::min<int64_t>(N, scratch_elems_ / K);
        if (rows <= 0) { std::fprintf(stderr, "prefill gemm: scratch too small for K=%lld\n", (long long) K); std::exit(1); }
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = std::min(rows, N - r0);
            bf16_to_f16_rows<<<1024, 256, 0, (cudaStream_t) stream_>>>(W + r0 * K, (__half*) scratch_, n * K);
            // STRATA_HC_GATED16: one product only (a slice's halves start at its own columns); STRATA_DBG_NAN counts
            // non-finite values in the widening, so it keeps it
            kept_f16_ = want_f16 && n == N && std::getenv("STRATA_DBG_NAN") == nullptr;
            f16_inplace(X, scratch_, Y + r0, T, n, K, ldy, kept_f16_);
        }
        return;
    }
#endif
    const float alpha = 1.0f;
#if defined(__HIPCC__)
    // Per-shape dual dispatch (STRATA_PF_DISPATCH + STRATA_PF_DISPATCH_BF16=1, default off): a measured table row sends this shape to our BF16 dense kernel
    // (E1).  Never the HC-down shape of STRATA_HCD_EXACT=1; false from the kernel (a shape it cannot take) falls through to the library below.
    if (!x_f16 && pf_dispatch_route(true, T, N, K, ldy, ldx, beta) == kPfDense &&
        strata::dispatch::served_if("pf.gemm.bf16.pf_dispatch", strata_pf_gemm_bf16_ld(X, ldx > 0 ? ldx : K, W, K, Y, T, N, K, ldy, beta, stream_))) return;
#endif
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    if (strata::dispatch::served_if("pf.gemm.bf16.hipblaslt", try_hipblaslt(hipblaslt_state_, strata::prefill::hipblaslt::InputType::bf16, X, W, Y, T, N, K, ldy,
                      beta, stream_, ldx))) {
        STRATA_ABSORB_HIPBLAS_STICKY("hipBLASLt bf16");
        return;
    }
#endif
#if defined(__HIPCC__)
    // a padded X (STRATA_PF_PAD, ldx > K) keeps the native call: the widening copies contiguous rows
    if (ldx == 0 && strata::dispatch::served_if("pf.gemm.bf16.rdna2_sgemm", rdna2_sgemm(X, W, Y, T, N, K, ldy, beta, true))) return;
#endif
#if !defined(__HIPCC__)
#if defined(STRATA_EXPERIMENTAL_SM60)
    constexpr bool kPascalPath = true;
#else
    constexpr bool kPascalPath = false;
#endif
    if (const int path = K > 0 ? bf16_path() : 0; (path == 1 && N > 1 && beta == 0.0f) || (path == 2 && kPascalPath)) {
        // FP16 (path 1) or FP32 (path 2, Pascal) copies of the weight and of X, converted in tiles.  Issue #1757: when
        // the buffers did not fit in the VRAM that was left (a stage of a layer split keeps ~100 MiB), this fell through
        // to the raw BF16 cuBLAS call, which a Pascal card answers with CUBLAS_STATUS_INTERNAL_ERROR (14).  Now the
        // weight is converted in tiles of N rows (the whole weight when it fits, as before) and X in slices; a card with
        // no room even for a tile says so.  A single output row stays cuBLAS's GEMV for path 1 (faster than the
        // conversions).  Every tile is a disjoint block of Y, so each gets the caller's beta.
        const int mult = path == 2 ? 2 : 1;   // 2-byte elements per converted value
        int64_t w_rows = N;
        int64_t x_rows = std::max<int64_t>(1, std::min<int64_t>(T, kXSliceElems / K));
        bool fit = false;
        for (;;) {
            if (grow(tc_w_, tc_w_elems_, mult * w_rows * K) && grow(tc_x_, tc_x_elems_, mult * x_rows * K)) { fit = true; break; }
            if (w_rows <= 64 && x_rows <= 64) break;
            w_rows = std::max<int64_t>(std::min<int64_t>(w_rows, 64), w_rows / 2);
            x_rows = std::max<int64_t>(std::min<int64_t>(x_rows, 64), x_rows / 2);
        }
        if (!fit && path == 2) {   // Pascal has no BF16 cuBLAS call to fall back to; Volta keeps its raw one below
            std::fprintf(stderr, "prefill gemm: no GPU memory left for the %s conversion buffers of a %lld x %lld BF16 weight "
                                 "(Pascal cards run the BF16 products through them); free VRAM on this card: raise "
                                 "--vram-reserve-mib, lower --max-context or --kv-resident, or give it fewer layers\n",
                         "FP32", (long long) N, (long long) K);
            std::exit(1);
        }
        if (fit) {
            for (int64_t n0 = 0; n0 < N; n0 += w_rows) {
                const int64_t nn = std::min<int64_t>(w_rows, N - n0);
                if (path == 2) {
#if defined(STRATA_EXPERIMENTAL_SM60)
                    float* const wf = reinterpret_cast<float*>(tc_w_);
                    float* const xf = reinterpret_cast<float*>(tc_x_);
                    bf16_to_f32(W + n0 * K, wf, nn * K, (cudaStream_t) stream_);
                    for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
                        const int64_t n = std::min<int64_t>(x_rows, T - t0);
                        bf16_to_f32(X + t0 * K, xf, n * K, (cudaStream_t) stream_);
                        ck(cublasSgemm((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) nn, (int) n, (int) K, &alpha,
                                       wf, (int) K, xf, (int) K, &beta, Y + t0 * ldy + n0, (int) ldy),
                           "cublasSgemm (bf16 on Pascal)");
                    }
#endif
                } else {
                    bf16_to_f16(W + n0 * K, tc_w_, nn * K, (cudaStream_t) stream_);
                    for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
                        const int64_t n = std::min<int64_t>(x_rows, T - t0);
                        if (x_f16) {   // already the converted values (the same slices: the same GEMMs)
                            f16(X + t0 * K, tc_w_, Y + t0 * ldy + n0, n, nn, K, ldy, beta);
                        } else {
                            bf16_to_f16(X + t0 * K, tc_x_, n * K, (cudaStream_t) stream_);
                            f16(tc_x_, tc_w_, Y + t0 * ldy + n0, n, nn, K, ldy, beta);
                        }
                    }
                }
            }
            return;
        }
    }
#endif
#if !defined(__HIPCC__)
    if (x_f16) {   // not the tensor-core path after all (one output row, or no room): X back to BF16, a slice at a time
        const int64_t x_rows = std::max<int64_t>(1, std::min<int64_t>(T, kXSliceElems / K));
        if (!grow(tc_x_, tc_x_elems_, x_rows * K)) {
            std::fprintf(stderr, "prefill gemm: no GPU memory for converting an FP16 image back to BF16\n");
            std::exit(1);
        }
        for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
            const int64_t n = std::min<int64_t>(x_rows, T - t0);
            f16_to_bf16_kernel<<<(unsigned) ((n * K + 255) / 256), 256, 0, (cudaStream_t) stream_>>>(
                reinterpret_cast<const __half*>(X + t0 * K), tc_x_, n * K);
            bf16(tc_x_, W, Y + t0 * ldy, n, N, K, ldy, beta, 0, false);
        }
        return;
    }
#endif
#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)
    if ((ldx == 0 || ldx == K) && T >= 128 && N >= 128 && K >= 128 && (N & 15) == 0 && (K & 31) == 0 &&
        strata::prefill::mxfp8::enabled()) {
        auto* ms = static_cast<strata::prefill::mxfp8::State*>(mxfp8_state_);
        if (ms == nullptr) {
            ms = new strata::prefill::mxfp8::State();
            mxfp8_state_ = ms;
        }
        const void* w_key = mxfp8_nocache_ ? nullptr : (const void*) W;
        if (ms->init(workspace_, ws_bytes_) &&
            ms->run_16(X, !x_f16, w_key, -2, W, true, Y, T, N, K, ldy, beta, (cudaStream_t) stream_, nullptr, nullptr,
                       nullptr)) {
            const int64_t T_al = T & ~15ll;
            const int64_t T_rem = T - T_al;
            if (T_rem > 0) {
                const int64_t ldy_eff = ldy > 0 ? ldy : N;
                bf16(X + T_al * K, W, Y + T_al * ldy_eff, T_rem, N, K, ldy, beta, ldx, x_f16);
            }
            return;
        }
    }
#endif
    // Column-major view: Y^T[N, T] = W[N, K] (stored K x N col-major, transposed) . X^T[K, T].
    ck(cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, W,
                    CUDA_R_16BF, (int) K, X, CUDA_R_16BF, (int) (ldx ? ldx : K), &beta, Y, CUDA_R_32F, (int) ldy,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
       "cublasGemmEx");
    strata::dispatch::served("pf.gemm.bf16.cublas");
    STRATA_ABSORB_HIPBLAS_STICKY("cublasGemmEx");
}

void Gemm::f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               float beta) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
#ifdef STRATA_USE_HIP
    // #313 (opt-in STRATA_WMMA_GEMM=1): RDNA3 / RDNA3.5 WMMA dense GEMM, before hipBLASLt (falls through when false)
    static const bool wmma_on = [] { const char* v = std::getenv("STRATA_WMMA_GEMM"); return v && v[0] != 0 && v[0] != '0'; }();
    static const bool pf_on = [] { const char* v = std::getenv("STRATA_PF_GEMM"); return v && v[0] == '1'; }();
    static const int64_t pf_min_t = [] { const char* v = std::getenv("STRATA_PF_SWITCH_MIN_T"); return v ? (int64_t) std::atoll(v) : (int64_t) 0; }();
    // Per-shape dual dispatch (STRATA_PF_DISPATCH, default off: kPfLegacy and the line below is the whole story).  kPfDense: the measured table sends this
    // shape to our dense kernel (even without STRATA_PF_GEMM=1: the table is the explicit request); kPfLibrary: it goes to the library, so STRATA_PF_GEMM=1
    // no longer takes it; STRATA_WMMA_GEMM (#313) below keeps its own switch.
    const int pf_route = pf_dispatch_route(false, T, N, K, ldy, 0, beta);
    if (pf_route == kPfDense) {
        if (strata::dispatch::served_if("pf.gemm.f16.pf_dispatch", strata_pf_gemm_f16(X, W, Y, T, N, K, ldy, beta, stream_))) return;
    } else if (pf_route == kPfLegacy && pf_on && T >= pf_min_t && strata::dispatch::served_if("pf.gemm.f16.pf_gemm", strata_pf_gemm_f16(X, W, Y, T, N, K, ldy, beta, stream_))) return;   // S23: opt-in
    if (wmma_on && T >= 16 && (beta == 0.0f || beta == 1.0f) &&
        strata::dispatch::served_if("pf.gemm.f16.wmma", strata_wmma_gemm_f16(X, W, Y, T, N, K, ldy, beta, stream_))) {
        return;
    }
#endif
#if defined(__HIPCC__)
    if (f16_io_ && beta == 0.0f) { strata::dispatch::served("pf.gemm.f16.inplace"); f16_inplace(X, W, Y, T, N, K, ldy); return; }
#endif
    const float alpha = 1.0f;
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    if (strata::dispatch::served_if("pf.gemm.f16.hipblaslt", try_hipblaslt(hipblaslt_state_, strata::prefill::hipblaslt::InputType::f16, X, W, Y, T, N, K, ldy,
                      beta, stream_))) {
        STRATA_ABSORB_HIPBLAS_STICKY("hipBLASLt f16");
        return;
    }
#endif
#if !defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60)
    // Pascal, STRATA_DENSE_F32=1: cublasSgemm on FP32 copies (dense_f32_on above: where it is bitwise the FP16 call)
    if (const int64_t min_t = beta == 0.0f ? dense_f32_min_t(N, K) : 0; min_t > 0 && T >= min_t && dense_f32_on()) {
        const int64_t n_sl = (T * K + kXSliceElems - 1) / kXSliceElems;   // even slices of at most 64 MiB as fp32
        const int64_t x_rows = (T + n_sl - 1) / n_sl;
        // grow() frees a buffer an earlier GEMM on this stream may still read
        if (tc_w_elems_ < 2 * N * K || tc_x_elems_ < 2 * x_rows * K) cudaStreamSynchronize((cudaStream_t) stream_);
        if (grow(tc_w_, tc_w_elems_, 2 * N * K) && grow(tc_x_, tc_x_elems_, 2 * x_rows * K)) {
            static bool said = false;
            if (!said) {
                said = true;
                std::fprintf(stderr, "prefill gemm: the dense projections' FP16 GEMMs run as cublasSgemm on FP32 copies "
                                     "(STRATA_DENSE_F32=1; gemm_f32_parity checks the bits against this cuBLAS)\n");
            }
            float* const wf = reinterpret_cast<float*>(tc_w_);
            float* const xf = reinterpret_cast<float*>(tc_x_);
            f16_to_f32(W, wf, N * K, (cudaStream_t) stream_);
            for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
                const int64_t n = std::min<int64_t>(x_rows, T - t0);
                f16_to_f32(X + t0 * K, xf, n * K, (cudaStream_t) stream_);
                ck(cublasSgemm((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) n, (int) K, &alpha, wf, (int) K,
                               xf, (int) K, &beta, Y + t0 * ldy, (int) ldy),
                   "cublasSgemm (FP16 operands, STRATA_DENSE_F32)");
            }
            return;
        }
        cudaGetLastError();   // no room for the copies: the FP16 call below
    }
#endif
#if defined(__HIPCC__)
    if (strata::dispatch::served_if("pf.gemm.f16.rdna2_sgemm", rdna2_sgemm(X, W, Y, T, N, K, ldy, beta, false))) return;
#endif
#if !defined(__HIPCC__)
    const auto f16_gemm = [&](cublasGemmAlgo_t algo) {
        return cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha,
                            W, CUDA_R_16F, (int) K, X, CUDA_R_16F, (int) K, &beta, Y, CUDA_R_32F, (int) ldy,
                            CUBLAS_COMPUTE_32F, algo);
    };
    // Issue #1650: with a second CUDA device initialized in the process, cuBLAS 12 answers the default algorithm of a
    // few shapes - narrow ones, and the set moves with K - with CUBLAS_STATUS_INTERNAL_ERROR; a fixed algorithm keeps
    // a kernel that state does not break.  Only the shapes that fail are moved (the failing call itself is harmless);
    // the wide shapes, for which the fixed algorithms are markedly slower, stay on the default.
    const int64_t shape = ((int64_t) K << 32) | (uint32_t) N;
    cublasGemmAlgo_t algo = CUBLAS_GEMM_DEFAULT;
    for (int i = 0; i < f16_algo_n_; ++i)
        if (f16_algo_shape_[i] == shape) { algo = CUBLAS_GEMM_ALGO2; break; }
    cublasStatus_t st = f16_gemm(algo);
    if (st == CUBLAS_STATUS_INTERNAL_ERROR && algo == CUBLAS_GEMM_DEFAULT) {
        if (f16_algo_n_ < kF16AlgoSlots) f16_algo_shape_[f16_algo_n_++] = shape;
        st = f16_gemm(CUBLAS_GEMM_ALGO2);
    }
    ck(st, "cublasGemmEx f16");
#else
    ck(cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, W,
                    CUDA_R_16F, (int) K, X, CUDA_R_16F, (int) K, &beta, Y, CUDA_R_32F, (int) ldy,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
       "cublasGemmEx f16");
#endif
    strata::dispatch::served("pf.gemm.f16.cublas");
    STRATA_ABSORB_HIPBLAS_STICKY("cublasGemmEx f16");
}

#if defined(STRATA_DENSE_MMQ_BUILD) && defined(__HIPCC__)   // dense MMQ (HIP, -DSTRATA_MMQ=ON): the owner re-decision of T-1942, 2026-12-07
bool Gemm::native_mmq(const uint16_t* X, int type, const void* W, float* Y, int64_t T, int64_t N, int64_t K,
                      int64_t ldy) {
    namespace mmq = strata::prefill::mmq;
    constexpr int64_t kRows = 1024, kMaxK = 8192;
    static const bool enabled = [] {
        const char* e = std::getenv("STRATA_DENSE_MMQ");
        return e && e[0] == '1';
    }();
    if (!enabled || mmq_failed_ || !mmq::dense_built() || !mmq::dense_fits(type, N)) return false;
    // K must be a multiple of 256: llama.cpp's MMQ loads the weights in 256-value K chunks, and the
    // chunk past a partial row reads past the row (the next row's bytes - or, for the last weight
    // row, bytes past the tensor, which no caller guarantees to be zeros). The MoE path is safe
    // because its gather buffers carry a zeroed tail; a dense tensor is passed as-is, so a K that
    // is not a full chunk multiple (e.g. the 640-value shared-expert down: 20 blocks of 32) stays on
    // the dequantize + cuBLAS path.
    if (K > kMaxK || K % 256 != 0) return false;
    int64_t R = scratch_elems_ / (2 * K);   // FP32 activations for a chunk fit in the FP16 dequant scratch
    if (R > kRows) R = kRows;
    if (R > T) R = T;
    if (R < 1) return false;
    if (ldy <= 0) ldy = N;

    const auto up = [](size_t v) { return (v + 255) & ~(size_t) 255; };
    // The row table is read past its end by llama.cpp's MMQ (mul_mat_q: a whole J-column tile from the start of each tile, J up to 128; the stream-k fixup:
    // up to roundup(max_rows, J) from the expert's first row): kRows + the margin of mmq_ids_margin.hpp (max_rows <= kRows), the identity written over all of it.
    // Exact, with only the 256 bytes of the bounds after it, a tile of 112 columns on a full chunk read 384 bytes past the table, 128 past the allocation.
    const size_t ids_rows = (size_t) mmq::mmq_ids_table_rows((uint64_t) kRows, (uint64_t) kRows);
    const size_t ident_off = up(mmq::q8_bytes(kRows, kMaxK));
    const size_t bounds_off = ident_off + up(ids_rows * 4);
    if (!mmq_buf_) {
        if (cudaMalloc(&mmq_buf_, bounds_off + 256) != cudaSuccess) {
            cudaGetLastError();
            mmq_failed_ = true;
            return false;
        }
        mmq_ctx_ = new mmq::Context();
        mmq::iota((int32_t*) ((uint8_t*) mmq_buf_ + ident_off), (int64_t) ids_rows, stream_);
        std::fprintf(stderr, "prefill gemm: dense MMQ on (STRATA_DENSE_MMQ=1)\n");
        // LOSSY: the activations are rounded to int8 (q8_1) before the product, so the text differs from the default (measured on Qwen3.6: cold prefill +32.8% at 32K, +17.9% at 64K, decode -1.7%)
        std::fprintf(stderr, "prefill gemm: STRATA_DENSE_MMQ is LOSSY: the dense prompt projections take int8 (q8_1) activations; the generated text can differ from the default\n");
    }
    void* xq = mmq_buf_;
    const int32_t* ident = (const int32_t*) ((uint8_t*) mmq_buf_ + ident_off);
    int32_t* bounds = (int32_t*) ((uint8_t*) mmq_buf_ + bounds_off);
    float* xf = (float*) scratch_;
    auto* ctx = static_cast<mmq::Context*>(mmq_ctx_);

    for (int64_t r0 = 0; r0 < T; r0 += R) {
        const int64_t rows = (T - r0 < R) ? T - r0 : R;
        mmq::f16_to_f32(X + r0 * K, xf, rows * K, stream_);
        mmq::quantize(xf, nullptr, xq, type, K, K, rows, stream_);
        mmq::set_bounds(bounds, (int32_t) rows, stream_);
        mmq::Product p;
        p.w = W;
        p.type = type;
        p.w_rows = N;
        p.w_cols = K;
        p.expert_bytes = mmq::matrix_bytes(type, N, K);
        p.n = 1;
        p.xq = xq;
        p.bounds = bounds;
        p.ids = ident;
        p.total_rows = rows;
        p.max_rows = rows;
        p.dst = Y + r0 * ldy;
        p.ld_dst = ldy;
        ctx->run(p, stream_);
    }
    return true;
}
#endif
void Gemm::f16_inplace(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                       bool keep_f16) {
#if defined(__HIPCC__)
    const float one = 1.0f, zero = 0.0f;
    bool done = false;
#if defined(STRATA_ROCBLAS_AVAILABLE)
    done = try_rocblas_f16o(rocblas_state_, X, W, Y, T, N, K, ldy);   // the table's kernel for this shape, if any
#endif
    if (!done) {
        ck(cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &one, W,
                        CUDA_R_16F, (int) K, X, CUDA_R_16F, (int) K, &zero, Y, CUDA_R_16F, (int) (2 * ldy),
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
           "cublasGemmEx f16 out");
    }
    static const bool dbg_nan = std::getenv("STRATA_DBG_NAN") != nullptr;
    if (keep_f16) return;   // the reader takes the halves (STRATA_HC_GATED16)
    widen_rows_f16<<<(unsigned) T, 256, 0, (cudaStream_t) stream_>>>(Y, N, ldy, dbg_nan ? 1 : 0);
    if (dbg_nan) {   // debug only: a sync per GEMM
        unsigned long long bad = 0, zero_count = 0;
        (void) hipStreamSynchronize((hipStream_t) stream_);
        if (hipMemcpyFromSymbol(&bad, HIP_SYMBOL(g_f16_nonfinite), sizeof bad) == hipSuccess && bad != 0) {
            std::fprintf(stderr, "strata prefill: STRATA_DBG_NAN: %llu non-finite FP16 GEMM outputs (T=%lld N=%lld K=%lld; FP16 ends at 65504)%s",
                         bad, (long long) T, (long long) N, (long long) K, "\n");
            (void) hipMemcpyToSymbol(HIP_SYMBOL(g_f16_nonfinite), &zero_count, sizeof zero_count);
        }
    }
#else
    (void) X; (void) W; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) keep_f16;
#endif
}

void Gemm::native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                  int64_t ldy, float beta, int64_t ldx) {
    strata::dispatch::served("pf.gemm.native");
#ifdef STRATA_USE_HIP
    // S23 (opt-in STRATA_PF_PAD=1, with STRATA_PF_GEMM=1 on chunks of STRATA_PF_SWITCH_MIN_T+ tokens): the weight
    // dequantized into the scratch with row stride K + 64 halves, so no 4 KB-multiple stride camps on the memory
    // channels (gemm_probe8: K 6144 19 -> 29 TFLOPS from W alone, 35 with X padded too).  Bitwise the same products.
    static const bool pad_on = [] { const char* v = std::getenv("STRATA_PF_PAD"); return v && v[0] == '1'; }();
    static const bool pf_on = [] { const char* v = std::getenv("STRATA_PF_GEMM"); return v && v[0] == '1'; }();
    static const int64_t pf_min_t = [] { const char* v = std::getenv("STRATA_PF_SWITCH_MIN_T"); return v ? (int64_t) std::atoll(v) : (int64_t) 0; }();
    // (strata_pf_padded_gemm_available(): the CURRENT device runs the padded gfx11 product.  On a gfx1151 + gfx1201 split the process-wide switch
    // is on for both stages; the gfx12 stage would dequantize the weight padded, find no product, and do it again unpadded below.)
    if (pad_on && pf_on && T >= pf_min_t && T >= 64 && N >= 512 && K % 32 == 0 && N * (K + 64) <= scratch_elems_ &&
        strata_pf_padded_gemm_available()) {
        const int64_t ldw = K + 64;
        if (strata::kernels::dequant_f16_ld(ggml_type, W_blocks, 0, N, K, ldw, scratch_, stream_) &&
            strata_pf_gemm_f16_ld(X, ldx > 0 ? ldx : K, scratch_, ldw, Y, T, N, K, ldy, beta, stream_)) {
            return;
        }
    }
#endif
    if (ldx > 0 && ldx != K) {
#ifdef STRATA_USE_HIP
        // X arrived padded but the weight cannot be (an i-quant without a strided dequant, or the scratch is too
        // small for N x (K + 64)): the weight unpadded, X read at its stride - the same products, the same bits
        const int64_t rows = scratch_elems_ / K;
        bool ok = rows > 0 && strata_pf_padded_gemm_available();
        if (ldy <= 0) ldy = N;
        for (int64_t r0 = 0; ok && r0 < N; r0 += rows) {
            const int64_t n = (N - r0 < rows) ? N - r0 : rows;
            strata::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
            ok = strata_pf_gemm_f16_ld(X, ldx, scratch_, K, Y + r0, T, n, K, ldy, beta, stream_);
        }
        if (ok) return;
#endif
        // Nothing took a padded X: the padded product is the gfx11 matrix cores' (STRATA_PF_PAD asks
        // strata_pf_padded_gemm_available() before padding now, so this is a stale producer or another card's
        // activation).  Copy the rows unpadded and run the ordinary paths - the same products, the same bits - rather
        // than ending the engine.
        const uint16_t* Xu = unpad_x(X, T, K, ldx);
        if (Xu != nullptr) {
            native(Xu, ggml_type, W_blocks, Y, T, N, K, ldy, beta, 0);
            return;
        }
        std::fprintf(stderr, "prefill gemm: a padded X (ldx %lld, K %lld) has no path on this card and could not be "
                             "copied unpadded (no device memory)\n", (long long) ldx, (long long) K);
        std::exit(1);
    }
#if defined(STRATA_DENSE_MMQ_BUILD) && defined(__HIPCC__)   // dense MMQ (HIP, -DSTRATA_MMQ=ON): the owner re-decision of T-1942, 2026-12-07
    if (beta == 0.0f && (ldx == 0 || ldx == K) && strata::dispatch::served_if("pf.gemm.native.mmq", native_mmq(X, ggml_type, W_blocks, Y, T, N, K, ldy))) return;
#endif
#if !defined(__HIPCC__)
    if (ggml_type == 40 && (ldx == 0 || ldx == K) &&
        strata::prefill::dense_fp4_tc::gemm_f16_nvfp4(X, W_blocks, Y, T, N, K, ldy, beta, stream_)) {
        return;
    }
#endif
#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)
    if ((ldx == 0 || ldx == K) && T >= 128 && N >= 128 && K >= 128 && (N & 15) == 0 && (K & 31) == 0 &&
        N * K <= scratch_elems_ && strata::prefill::mxfp8::enabled()) {
        auto* ms = static_cast<strata::prefill::mxfp8::State*>(mxfp8_state_);
        if (ms == nullptr) {
            ms = new strata::prefill::mxfp8::State();
            mxfp8_state_ = ms;
        }
        struct DeqCtx {
            int type;
            const void* w;
            int64_t n, k;
            void* st;
            void* side_ready;
            void* side_free;
            bool used_scratch = false;
        } dctx{ggml_type, W_blocks, N, K, stream_, side_scratch_ ? side_ready_[0] : nullptr,
               side_scratch_ ? side_free_[0] : nullptr, false};
        auto deq_fn = [](void* p, uint16_t* dst) -> bool {
            auto* c = static_cast<DeqCtx*>(p);
            if (c->side_ready) (void) cudaStreamWaitEvent((cudaStream_t) c->st, (cudaEvent_t) c->side_ready, 0);
            strata::kernels::dequant_f16(c->type, c->w, 0, c->n, c->k, dst, c->st);
            c->used_scratch = true;
            return true;
        };
        if (ms->init(workspace_, ws_bytes_) &&
            ms->run_16(X, false, W_blocks, ggml_type, nullptr, false, Y, T, N, K, ldy, beta, (cudaStream_t) stream_,
                       deq_fn, &dctx, scratch_)) {
            if (dctx.used_scratch && dctx.side_free)
                (void) cudaEventRecord((cudaEvent_t) dctx.side_free, (cudaStream_t) stream_);
            const int64_t T_al = T & ~15ll;
            const int64_t T_rem = T - T_al;
            if (T_rem > 0) {
                const int64_t ldy_eff = ldy > 0 ? ldy : N;
                native(X + T_al * K, ggml_type, W_blocks, Y + T_al * ldy_eff, T_rem, N, K, ldy, beta, ldx);
            }
            return;
        }
        if (dctx.used_scratch && dctx.side_free)
            (void) cudaEventRecord((cudaEvent_t) dctx.side_free, (cudaStream_t) stream_);
    }
#endif
#ifndef STRATA_USE_HIP
    // The FP16 weight kept on the device after its first dequant.  NOT bit-exact against the uncached sliced form on every
    // card (see the default below): off unless STRATA_PF_W16_CACHE_MIB is set.  When on it is sized by the card, never by the user.  It takes only VRAM nobody else holds: a weight is
    // cached while the card keeps kW16AutoReserve free afterwards (the MTP prompt capture, the batch windows and a long
    // prompt's buffers are allocated later, out of that room; a replica with 309 MiB free ran out of memory at 14K tokens),
    // so a card whose expert cache fills it caches nothing and a card with room (all experts resident) caches what the
    // prompt path uses (~6 GB for Qwen3.8).  STRATA_PF_W16_CACHE_MIB=N is an explicit budget (2 GiB kept free, as before),
    // =0 turns it off.
    if (w16_budget_ < 0) {
        const char* v = std::getenv("STRATA_PF_W16_CACHE_MIB");
        if (v != nullptr && std::strcmp(v, "auto") == 0) {
            // STRATA_PF_W16_CACHE_MIB=auto (tester switch, round0212 item 7): the automatic sizing - weights are cached while the card
            // keeps kW16AutoReserve free afterwards, so a card whose expert cache fills it caches nothing.  Not bit-exact (see below),
            // so it is not the default until the owner says yes.
            w16_budget_ = 16ll << 30;
            w16_reserve_ = kW16AutoReserve;
        } else if (v != nullptr) {
            w16_budget_ = (int64_t) std::atoll(v) * (1ll << 20);
            w16_reserve_ = 2ll << 30;
        } else {
            // INT3 turned the default off (11-01) because gemm_dequant_side_parity failed with it on sm_86 / sm_120 / sm_121.  That test builds its Gemm
            // with a 10.5 M-element scratch, smaller than four of its weights, so uncached those take the sliced path (several GEMMs) and cached they
            // take one full-N GEMM: not the engine.  The engine's scratch is GEMM_SCRATCH = 32 M elements and every dense projection of Qwen3.8
            // (largest attn_q, 31.5 M) fits it, so cached and uncached are the same GEMM on the same FP16 values (gemm_w16_parity: the engine's scratch,
            // shapes and types, bitwise).  Round0212 item 7: on when the engine says so (set_w16_auto_default: Linux CUDA with batch slots), else off
            // as in v0.2.9.  It takes only VRAM beyond kW16AutoReserve, so a card whose expert cache fills it caches nothing.  =0 turns it off.
            w16_budget_ = w16_auto_default_().load() ? (16ll << 30) : 0;
            w16_reserve_ = kW16AutoReserve;
        }
    }
    if (w16_budget_ > 0 && !side_scratch_) {
        const int64_t bytes = N * K * 2;
        uint16_t* cw = nullptr;
        for (const W16Entry& e : w16_)
            if (e.p == W_blocks && e.type == ggml_type && e.n == N && e.k == K) { cw = e.d; break; }
        if (cw == nullptr && w16_used_ + bytes <= w16_budget_) {
            size_t fb = 0, tb = 0;
            if (cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb > (size_t) bytes + (size_t) w16_reserve_ &&
                cudaMalloc((void**) &cw, (size_t) bytes) == cudaSuccess) {
                strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, cw, stream_);
                w16_.push_back({W_blocks, ggml_type, N, K, cw});
                w16_used_ += bytes;
            } else {
                (void) cudaGetLastError();
                cw = nullptr;
                if (w16_budget_ > 0 && !w16_logged_) {
                    w16_logged_ = true;
                    std::fprintf(stderr, "strata prefill: FP16 weight cache %lld MiB (the card keeps %lld MiB free; STRATA_PF_W16_CACHE_MIB=0 turns it off)\n",
                                 (long long) (w16_used_ >> 20), (long long) (w16_reserve_ >> 20));
                }
                w16_budget_ = w16_used_ > 0 ? w16_used_ : 0;   // out of room: stop trying
            }
        }
        if (cw != nullptr) {
            f16(X, cw, Y, T, N, K, ldy, beta);
            return;
        }
    }
#endif
    if (N * K > scratch_elems_) {
        // Too large for the scratch at once: in row slices.
        const int64_t rows = scratch_elems_ / K;
        if (rows <= 0) { std::fprintf(stderr, "prefill gemm: scratch too small for K=%lld\n", (long long) K); std::exit(1); }
        if (ldy <= 0) ldy = N;
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = (N - r0 < rows) ? N - r0 : rows;
            strata::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
            f16(X, scratch_, Y + r0, T, n, K, ldy, beta);
        }
        // the side stream's next dequant into scratch_ waits for these slices' reads and writes of it
        if (side_scratch_) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
        return;
    }
    if (side_scratch_) {
        // STRATA_DEQUANT_SIDE: the dequant on the side stream, into the scratch the compute stream read last but one.
        // free[cur] -> dequant -> ready[cur] -> GEMM -> free[cur] orders the dequant after the GEMM that last read
        // this scratch and the GEMM after the dequant that filled it, so every read and write of a scratch is where
        // the serial form had it - the same kernels, the same bits - and the dequant runs while the kernels queued
        // ahead of this GEMM do.
        uint16_t* const s = side_cur_ == 0 ? scratch_ : side_scratch_;
        (void) cudaStreamWaitEvent((cudaStream_t) side_stream_, (cudaEvent_t) side_free_[side_cur_], 0);
        strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, s, side_stream_);
        (void) cudaEventRecord((cudaEvent_t) side_ready_[side_cur_], (cudaStream_t) side_stream_);
        (void) cudaStreamWaitEvent((cudaStream_t) stream_, (cudaEvent_t) side_ready_[side_cur_], 0);
        f16(X, s, Y, T, N, K, ldy, beta);
        (void) cudaEventRecord((cudaEvent_t) side_free_[side_cur_], (cudaStream_t) stream_);
        side_cur_ ^= 1;
        return;
    }
    strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, scratch_, stream_);
    f16(X, scratch_, Y, T, N, K, ldy, beta);
}

}  // namespace strata::prefill
