// hl_h2h.cpp - T10 of the hipBLASLt program (PLAN-hipblaslt-program.md): per-shape head-to-head of
//   (a) every hipBLASLt solution the library will give for the shape (heuristic list, and with --all every kernel of getAllAlgos that
//       matmulIsAlgoSupported accepts at the workspace cap; this doubles as the T4 "how many solutions exist beyond the 9" census),
//   (b) hipblasGemmEx GEMM_DEFAULT (the engine's fallback path),
//   (c) with --rocblas-sweep: every rocBLAS solution index of rocblas_gemm_ex_get_solutions (beta API),
//   (d) with -DH2H_WITH_PFG (link engine/src/prefill/wmma_gemm.cu): our dense f16 kernel strata_pf_gemm_f16 (f16 cases only).
// Layout is the engine's: Y[T,N] f32 (ld ldy) = X[T,K] * W[N,K]^T, i.e. column-major hipBLAS C(N x T) = op(A=W as K x N, lda K)=T  x  B(X as K x T, ldb K).
// Timing follows the AMD tuner's habits the old tune_hipblaslt lacks: time-based clock-ramp warm-up per case, rotating operand sets (footprint >= --rot-mib, default 256 MiB,
// beyond the 7900 XT's 80 MB Infinity Cache), batches of --iters calls between two events, --reps interleaved batches in shuffled candidate order, median of the batch means.
// Accuracy gate (device side): rel L2 <= 1e-4 and max-abs <= 1e-2 against the hipblasGemmEx result (same gate as the tuner); a failing contender is reported, never ranked.
// NOT RUN anywhere (PC session 2026-12-03). Compile-checked on the PC only (hipc_check, SDK 10.2.0, device code + host syntax; no link, no GPU).
// 2026-12-03 (dm-disp, per-shape dual dispatch): the dense-kernel hook is now REAL.  The first run (hlh2h, T-2095 area) printed pfg=0 because the stage's
// compile of wmma_gemm.cu named an include directory that does not exist (include/platform/hip_compat; the tree has include/strata/platform/hip_compat), the
// compile failed silently and the harness was built without the arm.  Now (with -DH2H_WITH_PFG and the object of wmma_gemm.cu plus the stubs of
// h2h_pfg_stubs.cpp for the symbols the file references outside itself):
//   f16 : pfg:kernel_bk64 (strata_pf_gemm_f16: the engine's STRATA_PF_GEMM=1 launch, kernel chosen inside by N / K), with --pfg-variants also the
//         instantiated STRATA_PF_SCHED / NTSTORE / XSWZ / TILESEL variants (strata_pf_gemm_f16_ld_variant), wmma:generic_f16 (STRATA_WMMA_GEMM, #313)
//   bf16: pfg:bk64_bf16 (strata_pf_gemm_bf16_ld, the new BF16 128 x 256 BK 64 kernel; N >= 1024, K % 64 == 0), wmma:generic_bf16 (strata_wmma_gemm_bf16)
//   --dispatch-out FILE writes the per-shape table of pf_dispatch.hpp (STRATA_PF_DISPATCH=table): best library algorithm vs the best pfg: contender, the
//   library stays unless our kernel is faster by more than --margin-pct (default 3), the same rule (pfdisp::decide) the engine's auto pass uses.
// Box build (stage hlh2h): hipcc -O3 --offload-arch=gfx1100 -std=c++17 -o hl_h2h hl_h2h.cpp -lhipblas -lhipblaslt -lrocblas   (add -DH2H_WITH_PFG wmma_gemm.cu -DSTRATA_WMMA_GFX11 -I engine/include -I engine/src/prefill for arm (d)).
// --dump-names FILE: no timing; writes "dtype index fnv1a64(solution_name) fnv1a64(kernel_name) solution_name" for EVERY getAllAlgos entry of the TN / f32-out catalog of bf16 and f16 and exits
//   (plan T2: do the solution names of 10.0 / 10.2 / another build overlap, and does the KERNEL name drop GSU / WGM / StaggerU while the SOLUTION name keeps them).
// Usage: hl_h2h [--cases FILE] [--ws-mib 32] [--all] [--max-algos 600] [--rocblas-sweep] [--iters 20] [--reps 5] [--warm-ms 1500] [--rot-mib 256] [--csv OUT.csv] [--only dtype,T,N,K,ldy] [--pfg-variants] [--margin-pct 3] [--dispatch-out FILE]
//   FILE lines: "bf16 8192 10240 2560 10240" (dtype T N K ldy), '#' comments. Default = the 17 production (dtype,N,K,ldy) shapes at T = 8192 and 32768 plus bf16 N=320/K=10240 at T=4096.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#if __has_include(<rocblas/rocblas.h>)
#define ROCBLAS_BETA_FEATURES_API
#include <rocblas/rocblas.h>
#define H2H_HAVE_ROCBLAS 1
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#ifdef H2H_WITH_PFG
#include "wmma_gemm.h"   // engine/src/prefill: strata_pf_gemm_f16, strata_pf_gemm_f16_ld_variant, strata_pf_gemm_bf16_ld, strata_wmma_gemm_f16 / _bf16
#endif
#if __has_include("pf_dispatch.hpp")
#include "pf_dispatch.hpp"   // -I engine/src/prefill: the table format and the decision rule of the engine (header only)
#define H2H_HAVE_DISPATCH 1
#endif

#define HC(call) do { const hipError_t e_ = (call); if (e_ != hipSuccess) { std::fprintf(stderr, "HIP %s:%d %s: %s\n", __FILE__, __LINE__, #call, hipGetErrorString(e_)); std::exit(2); } } while (0)
#define BC(call) do { const hipblasStatus_t e_ = (call); if (e_ != HIPBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "hipBLAS(Lt) %s:%d %s: status=%d\n", __FILE__, __LINE__, #call, (int) e_); std::exit(2); } } while (0)

namespace {

struct Shape { bool bf16; int t, n, k, ldy; };
struct Opt {
    std::string cases_file, csv, only, dump_names;
    size_t ws = 32u << 20;
    bool all = false, rocblas_sweep = false;
    int max_algos = 600, iters = 20, reps = 5, warm_ms = 1500;
    size_t rot_bytes = 256u << 20;
    bool pfg_variants = false;      // --pfg-variants: also time the instantiated kernel_bk64 variants (f16)
    double margin_pct = 3.0;        // --margin-pct: our kernel must beat the best library algorithm by more than this for a `dense` row
    std::string dispatch_out;       // --dispatch-out FILE: the pf_dispatch.hpp table (needs -I engine/src/prefill)
};

// Device-side error partials: per block sum (d^2), sum (r^2), max |d|, and a non-finite flag.
__global__ void k_err(const float* ref, const float* got, size_t n_elems, int n, int ld, int t, double* part_d2, double* part_r2, float* part_max, int* part_bad) {
    __shared__ double sd[256], sr[256];
    __shared__ float sm[256];
    __shared__ int sb[256];
    double d2 = 0, r2 = 0; float mx = 0; int bad = 0;
    const size_t total = (size_t) n * t;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t) gridDim.x * blockDim.x) {
        const size_t col = i / n, row = i % n;
        const size_t idx = col * ld + row;
        const float r = ref[idx], g = got[idx];
        const float d = g - r;
        if (!isfinite(r) || !isfinite(g)) { bad = 1; continue; }
        d2 += (double) d * d; r2 += (double) r * r; mx = fmaxf(mx, fabsf(d));
    }
    (void) n_elems;
    sd[threadIdx.x] = d2; sr[threadIdx.x] = r2; sm[threadIdx.x] = mx; sb[threadIdx.x] = bad;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) {
            sd[threadIdx.x] += sd[threadIdx.x + s]; sr[threadIdx.x] += sr[threadIdx.x + s];
            sm[threadIdx.x] = fmaxf(sm[threadIdx.x], sm[threadIdx.x + s]); sb[threadIdx.x] |= sb[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { part_d2[blockIdx.x] = sd[0]; part_r2[blockIdx.x] = sr[0]; part_max[blockIdx.x] = sm[0]; part_bad[blockIdx.x] = sb[0]; }
}

uint16_t to_bits(float x, bool bf16) {
    if (bf16) { uint32_t u; std::memcpy(&u, &x, 4); u += 0x7FFFu + ((u >> 16) & 1u); return (uint16_t) (u >> 16); }   // round to nearest even
    const __half h = __float2half_rn(x); uint16_t b; std::memcpy(&b, &h, 2); return b;
}

struct Contender {
    std::string name;                         // e.g. lt:971:MT96x96x32_WGM8, blas:default, rocblas:1234, pfg
    std::function<bool()> run;                // enqueue one GEMM on the stream, true when the call was accepted
    std::function<void(int)> bind;            // select operand set r (rotation)
    std::vector<double> ms;                   // batch means
    bool ok = true; double rel_l2 = 0, max_abs = 0; std::string note;
    size_t workspace = 0;
};

std::string short_tag(const std::string& sol) {
    static const std::regex mt(R"(MT\d+x\d+x\d+)"), gsu(R"(_GSU(\d+)_)"), wgm(R"(_WGM(\d+)_)"), su(R"(_SU(\d+)_)");
    std::smatch m; std::string t;
    if (std::regex_search(sol, m, mt)) t += m.str();
    if (std::regex_search(sol, m, gsu)) t += "_GSU" + m[1].str();
    if (std::regex_search(sol, m, wgm)) t += "_WGM" + m[1].str();
    if (std::regex_search(sol, m, su)) t += "_SU" + m[1].str();
    return t.empty() ? "?" : t;
}
double median(std::vector<double> v) { if (v.empty()) return 0; std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

std::vector<Shape> default_cases() {
    std::vector<Shape> v;
    struct S { bool bf16; int n, k, ldy; };
    const S shapes[] = {
        {true, 10240, 2560, 10240}, {true, 320, 10240, 320}, {true, 10240, 320, 10240}, {true, 2560, 2560, 2560}, {true, 128, 2560, 128}, {true, 512, 2560, 512}, {true, 48, 2560, 96},
        {false, 12288, 2560, 12288}, {false, 10240, 2560, 10240}, {false, 6144, 2560, 6144}, {false, 2560, 6144, 2560}, {false, 1280, 2560, 1280}, {false, 640, 2560, 640}, {false, 2560, 640, 2560}, {false, 512, 2560, 512}};
    for (const auto& s : shapes) for (int t : {8192, 32768}) v.push_back({s.bf16, t, s.n, s.k, s.ldy});
    v.push_back({true, 4096, 320, 10240, 320});
    return v;
}
std::vector<Shape> read_cases(const std::string& path) {
    std::vector<Shape> v; std::ifstream f(path);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(2); }
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream is(line); std::string d; Shape s{};
        if (!(is >> d >> s.t >> s.n >> s.k >> s.ldy) || (d != "bf16" && d != "f16")) { std::fprintf(stderr, "bad case line: %s\n", line.c_str()); std::exit(2); }
        s.bf16 = d == "bf16"; v.push_back(s);
    }
    return v;
}

struct Operands {                              // rotation sets
    int nrot = 1;
    std::vector<void*> a, b; void* y = nullptr; void* ref = nullptr; void* ws = nullptr; size_t ws_bytes = 0;
    ~Operands() { for (void* p : a) if (p) (void) hipFree(p); for (void* p : b) if (p) (void) hipFree(p); if (y) (void) hipFree(y); if (ref) (void) hipFree(ref); if (ws) (void) hipFree(ws); }
};

}  // namespace

int main(int argc, char** argv) {
    Opt o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--cases") o.cases_file = next();
        else if (a == "--ws-mib") o.ws = (size_t) std::strtoull(next().c_str(), nullptr, 10) << 20;
        else if (a == "--all") o.all = true;
        else if (a == "--max-algos") o.max_algos = std::atoi(next().c_str());
        else if (a == "--rocblas-sweep") o.rocblas_sweep = true;
        else if (a == "--iters") o.iters = std::atoi(next().c_str());
        else if (a == "--reps") o.reps = std::atoi(next().c_str());
        else if (a == "--warm-ms") o.warm_ms = std::atoi(next().c_str());
        else if (a == "--rot-mib") o.rot_bytes = (size_t) std::strtoull(next().c_str(), nullptr, 10) << 20;
        else if (a == "--csv") o.csv = next();
        else if (a == "--only") o.only = next();
        else if (a == "--dump-names") o.dump_names = next();
        else if (a == "--pfg-variants") o.pfg_variants = true;
        else if (a == "--margin-pct") o.margin_pct = std::atof(next().c_str());
        else if (a == "--dispatch-out") o.dispatch_out = next();
        else { std::fprintf(stderr, "unknown option %s (see the header of hl_h2h.cpp)\n", a.c_str()); return 2; }
    }
    if (!o.dump_names.empty()) {
        hipblasLtHandle_t h = nullptr; BC(hipblasLtCreate(&h));
        int ver = 0; BC(hipblasLtGetVersion(h, &ver));
        FILE* f = std::fopen(o.dump_names.c_str(), "w");
        if (!f) { std::fprintf(stderr, "cannot write %s\n", o.dump_names.c_str()); return 2; }
        auto fnv = [](const std::string& x) { uint64_t v = 1469598103934665603ull; for (unsigned char c : x) { v ^= c; v *= 1099511628211ull; } return v; };
        std::fprintf(f, "# hipblaslt_version %d\n", ver);
        for (int bf = 1; bf >= 0; --bf) {
            const hipDataType t = bf ? HIP_R_16BF : HIP_R_16F;
            std::vector<hipblasLtMatmulHeuristicResult_t> all;
            const hipblasStatus_t st = hipblaslt_ext::getAllAlgos(h, hipblaslt_ext::GemmType::HIPBLASLT_GEMM, HIPBLAS_OP_T, HIPBLAS_OP_N, t, t, HIP_R_32F, HIP_R_32F, HIPBLAS_COMPUTE_32F, all);
            std::printf("dump-names dtype=%s status=%d algos=%zu\n", bf ? "bf16" : "f16", (int) st, all.size());
            for (auto& r : all) {
                const std::string sol = hipblaslt_ext::getSolutionNameFromAlgo(h, r.algo), ker = hipblaslt_ext::getKernelNameFromAlgo(h, r.algo);
                std::fprintf(f, "%s %d %016llx %016llx %s\n", bf ? "bf16" : "f16", hipblaslt_ext::getIndexFromAlgo(r.algo), (unsigned long long) fnv(sol), (unsigned long long) fnv(ker), sol.c_str());
            }
        }
        std::fclose(f); (void) hipblasLtDestroy(h);
        std::printf("HL_H2H_DONE\n");
        return 0;
    }
    std::vector<Shape> cases = o.cases_file.empty() ? default_cases() : read_cases(o.cases_file);
    if (!o.only.empty()) {
        std::istringstream is(o.only); std::string d, tok; Shape s{}; std::getline(is, d, ',');
        std::getline(is, tok, ','); s.t = std::atoi(tok.c_str()); std::getline(is, tok, ','); s.n = std::atoi(tok.c_str());
        std::getline(is, tok, ','); s.k = std::atoi(tok.c_str()); std::getline(is, tok, ','); s.ldy = std::atoi(tok.c_str()); s.bf16 = d == "bf16";
        cases = {s};
    }

    hipblasHandle_t blas = nullptr; hipblasLtHandle_t lt = nullptr;
    BC(hipblasCreate(&blas)); BC(hipblasLtCreate(&lt));
    hipStream_t stream = nullptr; HC(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    BC(hipblasSetStream(blas, stream));
    int ltver = 0; BC(hipblasLtGetVersion(lt, &ltver));
    hipDeviceProp_t prop{}; HC(hipGetDeviceProperties(&prop, 0));
    std::printf("meta arch=%s hipblaslt_version=%d ws_mib=%zu iters=%d reps=%d warm_ms=%d rot_mib=%zu all=%d rocblas_sweep=%d pfg=%d\n", prop.gcnArchName, ltver, o.ws >> 20, o.iters, o.reps, o.warm_ms,
                o.rot_bytes >> 20, (int) o.all, (int) o.rocblas_sweep,
#ifdef H2H_WITH_PFG
                1
#else
                0
#endif
    );
    FILE* csv = o.csv.empty() ? nullptr : std::fopen(o.csv.c_str(), "w");
    if (csv) std::fprintf(csv, "dtype,T,N,K,ldy,contender,ms,tflops,rel_l2,max_abs,ok,workspace_bytes,note\n");
    std::mt19937 rng(12345);
#ifdef H2H_HAVE_DISPATCH
    std::vector<strata::prefill::pfdisp::Row> dispatch_rows;
#endif

    for (const Shape& s : cases) {
        const hipDataType it = s.bf16 ? HIP_R_16BF : HIP_R_16F;
        const size_t na = (size_t) s.k * s.n, nb = (size_t) s.k * s.t, ny = (size_t) s.ldy * s.t;
        const size_t set_bytes = (na + nb) * 2;
        Operands op;
        size_t free_b = 0, total_b = 0; HC(hipMemGetInfo(&free_b, &total_b));
        const size_t fixed = ny * 4 * 2 + o.ws + (64u << 20);
        int nrot = (int) std::min<size_t>(8, std::max<size_t>(1, (o.rot_bytes + set_bytes - 1) / set_bytes));
        while (nrot > 1 && fixed + (size_t) nrot * set_bytes > free_b * 9 / 10) --nrot;
        if (fixed + set_bytes > free_b * 9 / 10) { std::printf("skip dtype=%s T=%d N=%d K=%d ldy=%d: needs %.1f GiB, free %.1f GiB\n", s.bf16 ? "bf16" : "f16", s.t, s.n, s.k, s.ldy, (fixed + set_bytes) / 1073741824.0, free_b / 1073741824.0); continue; }
        op.nrot = nrot;
        std::vector<uint16_t> ha(na), hb(nb);
        { std::uniform_real_distribution<float> d(-1.f, 1.f); for (auto& x : ha) x = to_bits(d(rng), s.bf16); for (auto& x : hb) x = to_bits(d(rng), s.bf16); }
        for (int r = 0; r < nrot; ++r) {
            void *pa = nullptr, *pb = nullptr; HC(hipMalloc(&pa, na * 2)); HC(hipMalloc(&pb, nb * 2));
            HC(hipMemcpy(pa, ha.data(), na * 2, hipMemcpyHostToDevice)); HC(hipMemcpy(pb, hb.data(), nb * 2, hipMemcpyHostToDevice));
            op.a.push_back(pa); op.b.push_back(pb);
        }
        HC(hipMalloc(&op.y, ny * 4)); HC(hipMalloc(&op.ref, ny * 4)); op.ws_bytes = o.ws; if (o.ws) HC(hipMalloc(&op.ws, o.ws));
        int cur = 0;   // current rotation index, shared by all contenders' run lambdas
        const float alpha = 1.f, beta = 0.f;
        const int m = s.n, n = s.t, k = s.k;

        // ---- hipBLASLt descriptors (as the engine's gemm.cu: TN, f32 C/D, compute 32F)
        hipblasLtMatmulDesc_t mm = nullptr; hipblasLtMatrixLayout_t ad = nullptr, bd = nullptr, cd = nullptr;
        BC(hipblasLtMatmulDescCreate(&mm, HIPBLAS_COMPUTE_32F, HIP_R_32F));
        const hipblasOperation_t ta = HIPBLAS_OP_T, tb = HIPBLAS_OP_N;
        BC(hipblasLtMatmulDescSetAttribute(mm, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
        BC(hipblasLtMatmulDescSetAttribute(mm, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
        BC(hipblasLtMatrixLayoutCreate(&ad, it, k, m, k)); BC(hipblasLtMatrixLayoutCreate(&bd, it, k, n, k)); BC(hipblasLtMatrixLayoutCreate(&cd, HIP_R_32F, m, n, s.ldy));

        std::vector<std::unique_ptr<Contender>> cs;
        auto add = [&](std::unique_ptr<Contender> c) { cs.push_back(std::move(c)); };
        // baseline = reference
        {
            auto c = std::make_unique<Contender>(); c->name = "blas:default";
            c->run = [&, it] { return hipblasGemmEx(blas, ta, tb, m, n, k, &alpha, op.a[cur], it, k, op.b[cur], it, k, &beta, op.y, HIP_R_32F, s.ldy, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT) == HIPBLAS_STATUS_SUCCESS; };
            add(std::move(c));
        }
        // hipBLASLt: heuristic list, then (--all) getAllAlgos
        std::set<int> seen; int n_heur = 0, n_all = 0, n_supported = 0;
        auto add_algo = [&](hipblasLtMatmulAlgo_t algo, const char* src) {
            const int idx = hipblaslt_ext::getIndexFromAlgo(algo);
            if (!seen.insert(idx).second) return;
            size_t need = 0;
            hipblasLtMatmulAlgo_t a2 = algo;
            if (hipblaslt_ext::matmulIsAlgoSupported(lt, mm, &alpha, ad, bd, &beta, cd, cd, a2, need) != HIPBLAS_STATUS_SUCCESS) return;
            if (need > o.ws) return;
            ++n_supported;
            auto c = std::make_unique<Contender>();
            const std::string sol = hipblaslt_ext::getSolutionNameFromAlgo(lt, algo);
            c->name = "lt:" + std::to_string(idx) + ":" + short_tag(sol); c->note = std::string(src) + (need ? " ws=" + std::to_string(need) : ""); c->workspace = need;
            c->run = [&, a2]() mutable { return hipblasLtMatmul(lt, mm, &alpha, op.a[cur], ad, op.b[cur], bd, &beta, op.y, cd, op.y, cd, &a2, op.ws, op.ws_bytes, stream) == HIPBLAS_STATUS_SUCCESS; };
            add(std::move(c));
        };
        {
            hipblasLtMatmulPreference_t pref = nullptr; BC(hipblasLtMatmulPreferenceCreate(&pref));
            const uint64_t lim = o.ws; BC(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lim, sizeof(lim)));
            std::vector<hipblasLtMatmulHeuristicResult_t> hr(64); int cnt = 0;
            if (hipblasLtMatmulAlgoGetHeuristic(lt, mm, ad, bd, cd, cd, pref, 64, hr.data(), &cnt) == HIPBLAS_STATUS_SUCCESS)
                for (int i = 0; i < cnt; ++i) if (hr[i].state == HIPBLAS_STATUS_SUCCESS) { ++n_heur; add_algo(hr[i].algo, ("heur#" + std::to_string(i)).c_str()); }
            (void) hipblasLtMatmulPreferenceDestroy(pref);
        }
        if (o.all) {
            std::vector<hipblasLtMatmulHeuristicResult_t> all;
            const hipblasStatus_t st = hipblaslt_ext::getAllAlgos(lt, hipblaslt_ext::GemmType::HIPBLASLT_GEMM, ta, tb, it, it, HIP_R_32F, HIP_R_32F, HIPBLAS_COMPUTE_32F, all);
            if (st == HIPBLAS_STATUS_SUCCESS) { n_all = (int) all.size(); for (size_t i = 0; i < all.size() && (int) i < o.max_algos; ++i) add_algo(all[i].algo, "all"); }
            else std::printf("getAllAlgos status=%d\n", (int) st);
        }
        std::printf("case dtype=%s T=%d N=%d K=%d ldy=%d nrot=%d heuristic_ok=%d getAllAlgos=%d lt_candidates=%d (ws cap %zu MiB)\n", s.bf16 ? "bf16" : "f16", s.t, s.n, s.k, s.ldy, nrot, n_heur, n_all, n_supported, o.ws >> 20);
#ifdef H2H_HAVE_ROCBLAS
        rocblas_handle rb = nullptr;
        if (o.rocblas_sweep && rocblas_create_handle(&rb) == rocblas_status_success) {
            rocblas_set_stream(rb, stream);
            const rocblas_datatype rt = s.bf16 ? rocblas_datatype_bf16_r : rocblas_datatype_f16_r;
            rocblas_int nsol = 0;
            auto get = [&](rocblas_int* arr, rocblas_int* sz) {
                return rocblas_gemm_ex_get_solutions(rb, rocblas_operation_transpose, rocblas_operation_none, m, n, k, &alpha, op.a[0], rt, k, op.b[0], rt, k, &beta, op.y, rocblas_datatype_f32_r, s.ldy, op.y, rocblas_datatype_f32_r, s.ldy,
                                                     rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, 0, arr, sz);
            };
            if (get(nullptr, &nsol) == rocblas_status_success && nsol > 0) {
                std::vector<rocblas_int> sols(nsol); rocblas_int sz = nsol;
                if (get(sols.data(), &sz) == rocblas_status_success) {
                    std::printf("  rocblas solutions: %d\n", (int) sz);
                    for (int i = 0; i < sz; ++i) {
                        auto c = std::make_unique<Contender>(); c->name = "rocblas:" + std::to_string(sols[i]);
                        const rocblas_int sidx = sols[i];
                        c->run = [&, sidx, rt] {
                            return rocblas_gemm_ex(rb, rocblas_operation_transpose, rocblas_operation_none, m, n, k, &alpha, op.a[cur], rt, k, op.b[cur], rt, k, &beta, op.y, rocblas_datatype_f32_r, s.ldy, op.y, rocblas_datatype_f32_r, s.ldy,
                                                   rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, sidx, 0) == rocblas_status_success; };
                        add(std::move(c));
                    }
                }
            }
        }
#endif
#ifdef H2H_WITH_PFG
        // our dense kernels ("pfg:*" = the dense GEMMs the dispatch can choose) and the generic WMMA kernels ("wmma:*", STRATA_WMMA_GEMM, #313; not routed)
        const auto add_pfg = [&](const char* name, std::function<bool()> run) {
            auto c = std::make_unique<Contender>(); c->name = name; c->run = std::move(run); add(std::move(c));
        };
        if (!s.bf16) {
            add_pfg("pfg:kernel_bk64", [&] { return strata_pf_gemm_f16((const uint16_t*) op.b[cur], (const uint16_t*) op.a[cur], (float*) op.y, s.t, s.n, s.k, s.ldy, 0.f, stream); });
            add_pfg("wmma:generic_f16", [&] { return strata_wmma_gemm_f16((const uint16_t*) op.b[cur], (const uint16_t*) op.a[cur], (float*) op.y, s.t, s.n, s.k, s.ldy, 0.f, stream); });
            if (o.pfg_variants) {
                // the instantiated kernel_bk64 variants (sched, nts, xs, tilesel) of wmma_gemm.cu; a combination the shape cannot use answers false and is dropped
                static const int var[][4] = {{3, 0, 0, 0}, {0, 1, 0, 0}, {0, 2, 0, 0}, {0, 0, 1, 0}, {1, 0, 1, 0}, {1, 1, 1, 0}, {1, 2, 1, 0}, {0, 0, 0, 1}};
                for (const auto& v : var) {
                    char nm[48]; std::snprintf(nm, sizeof nm, "pfg:var_s%dn%dx%dt%d", v[0], v[1], v[2], v[3]);
                    const int a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
                    add_pfg(nm, [&, a0, a1, a2, a3] { return strata_pf_gemm_f16_ld_variant((const uint16_t*) op.b[cur], s.k, (const uint16_t*) op.a[cur], s.k, (float*) op.y, s.t, s.n, s.k, s.ldy, 0.f, stream, a0, a1, a2, a3); });
                }
            }
        } else {
            add_pfg("pfg:bk64_bf16", [&] { return strata_pf_gemm_bf16_ld((const uint16_t*) op.b[cur], s.k, (const uint16_t*) op.a[cur], s.k, (float*) op.y, s.t, s.n, s.k, s.ldy, 0.f, stream); });
            add_pfg("wmma:generic_bf16", [&] { return strata_wmma_gemm_bf16((const uint16_t*) op.b[cur], (const uint16_t*) op.a[cur], (float*) op.y, s.t, s.n, s.k, s.ldy, 0.f, stream); });
        }
#endif
        // ---- reference result + accuracy gate (the reference is blas:default; rotation set 0)
        cur = 0;
        HC(hipMemset(op.y, 0, ny * 4));
        cs[0]->run(); HC(hipStreamSynchronize(stream));
        HC(hipMemcpyAsync(op.ref, op.y, ny * 4, hipMemcpyDeviceToDevice, stream)); HC(hipStreamSynchronize(stream));
        const int blocks = 1024;
        double *pd2, *pr2; float* pmx; int* pbd;
        HC(hipMalloc((void**) &pd2, blocks * 8)); HC(hipMalloc((void**) &pr2, blocks * 8)); HC(hipMalloc((void**) &pmx, blocks * 4)); HC(hipMalloc((void**) &pbd, blocks * 4));
        std::vector<double> h1(blocks), h2(blocks); std::vector<float> h3(blocks); std::vector<int> h4(blocks);
        for (size_t ci = 1; ci < cs.size(); ++ci) {
            Contender& c = *cs[ci];
            HC(hipMemset(op.y, 0, ny * 4));
            if (!c.run()) { c.ok = false; c.note += (c.name.rfind("pfg:", 0) == 0 || c.name.rfind("wmma:", 0) == 0) ? " not_taken_for_this_shape" : " launch_failed"; continue; }
            HC(hipStreamSynchronize(stream));
            hipLaunchKernelGGL(k_err, dim3(blocks), dim3(256), 0, stream, (const float*) op.ref, (const float*) op.y, ny, s.n, s.ldy, s.t, pd2, pr2, pmx, pbd);
            HC(hipStreamSynchronize(stream));
            HC(hipMemcpy(h1.data(), pd2, blocks * 8, hipMemcpyDeviceToHost)); HC(hipMemcpy(h2.data(), pr2, blocks * 8, hipMemcpyDeviceToHost));
            HC(hipMemcpy(h3.data(), pmx, blocks * 4, hipMemcpyDeviceToHost)); HC(hipMemcpy(h4.data(), pbd, blocks * 4, hipMemcpyDeviceToHost));
            double d2 = 0, r2 = 0; float mx = 0; int bad = 0;
            for (int b = 0; b < blocks; ++b) { d2 += h1[b]; r2 += h2[b]; mx = std::max(mx, h3[b]); bad |= h4[b]; }
            c.rel_l2 = std::sqrt(d2 / std::max(r2, 1e-300)); c.max_abs = mx;
            c.ok = !bad && c.rel_l2 <= 1e-4 && c.max_abs <= 1e-2;
            if (!c.ok) c.note += bad ? " nonfinite" : " accuracy_gate";
        }
        (void) hipFree(pd2); (void) hipFree(pr2); (void) hipFree(pmx); (void) hipFree(pbd);

        // ---- clock ramp: the baseline GEMM in a loop for warm_ms
        {
            const auto t0 = std::chrono::steady_clock::now();
            while (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count() < o.warm_ms) { for (int i = 0; i < 4; ++i) { cur = i % nrot; cs[0]->run(); } HC(hipStreamSynchronize(stream)); }
        }
        // ---- timed: reps x shuffled candidates x batch of iters (rotating operand sets), event-timed
        hipEvent_t e0, e1; HC(hipEventCreate(&e0)); HC(hipEventCreate(&e1));
        std::vector<size_t> order; for (size_t i = 0; i < cs.size(); ++i) if (cs[i]->ok) order.push_back(i);
        for (int rep = 0; rep < o.reps; ++rep) {
            std::shuffle(order.begin(), order.end(), rng);
            for (size_t ci : order) {
                Contender& c = *cs[ci];
                cur = 0; for (int w = 0; w < 2; ++w) c.run(); HC(hipStreamSynchronize(stream));
                HC(hipEventRecord(e0, stream));
                bool good = true;
                for (int i = 0; i < o.iters; ++i) { cur = i % nrot; good = c.run() && good; }
                HC(hipEventRecord(e1, stream)); HC(hipEventSynchronize(e1));
                float ms = 0; HC(hipEventElapsedTime(&ms, e0, e1));
                if (!good) { c.ok = false; c.note += " run_failed"; continue; }
                c.ms.push_back(ms / o.iters);
            }
        }
        HC(hipEventDestroy(e0)); HC(hipEventDestroy(e1));
        // ---- report
        const double flop = 2.0 * s.t * (double) s.n * s.k;
        std::vector<std::pair<double, size_t>> rank;
        for (size_t i = 0; i < cs.size(); ++i) if (cs[i]->ok && !cs[i]->ms.empty()) rank.push_back({median(cs[i]->ms), i});
        std::sort(rank.begin(), rank.end());
        const double blas_ms = cs[0]->ms.empty() ? 0 : median(cs[0]->ms);
        double best_lt = 0, best_rb = 0, pfg = 0, wmma = 0; std::string best_lt_name, best_rb_name, pfg_name, wmma_name;
        for (auto& r : rank) {
            const Contender& c = *cs[r.second];
            if (c.name.rfind("lt:", 0) == 0 && best_lt == 0) { best_lt = r.first; best_lt_name = c.name; }
            if (c.name.rfind("rocblas:", 0) == 0 && best_rb == 0) { best_rb = r.first; best_rb_name = c.name; }
            if (c.name.rfind("pfg:", 0) == 0 && pfg == 0) { pfg = r.first; pfg_name = c.name; }      // rank is ascending ms: the first one is the best
            if (c.name.rfind("wmma:", 0) == 0 && wmma == 0) { wmma = r.first; wmma_name = c.name; }
        }
        for (size_t i = 0; i < cs.size(); ++i) {
            const Contender& c = *cs[i];
            const double ms = c.ms.empty() ? 0 : median(c.ms);
            if (csv) std::fprintf(csv, "%s,%d,%d,%d,%d,%s,%.5f,%.2f,%.3g,%.3g,%d,%zu,%s\n", s.bf16 ? "bf16" : "f16", s.t, s.n, s.k, s.ldy, c.name.c_str(), ms, ms > 0 ? flop / ms / 1e9 : 0.0, c.rel_l2, c.max_abs, (int) c.ok, c.workspace, c.note.c_str());
        }
        for (size_t i = 0; i < std::min<size_t>(rank.size(), 6); ++i) {
            const Contender& c = *cs[rank[i].second];
            std::printf("  #%zu %-44s %9.4f ms %7.2f TFLOPS rel_l2=%.2e %s\n", i + 1, c.name.c_str(), rank[i].first, flop / rank[i].first / 1e9, c.rel_l2, c.note.c_str());
        }
        std::printf("RESULT dtype=%s T=%d N=%d K=%d ldy=%d best_lt=%s %.4f ms | blas_default %.4f ms (x%.2f) | best_rocblas=%s %.4f ms | pfg %.4f ms | best_lt_vs_rocblas=%.3f best_lt_vs_pfg=%.3f (>1: library faster)\n",
                    s.bf16 ? "bf16" : "f16", s.t, s.n, s.k, s.ldy, best_lt_name.c_str(), best_lt, blas_ms, best_lt > 0 ? blas_ms / best_lt : 0.0, best_rb_name.c_str(), best_rb, pfg,
                    best_rb > 0 && best_lt > 0 ? best_rb / best_lt : 0.0, pfg > 0 && best_lt > 0 ? pfg / best_lt : 0.0);
        // the per-shape row of the dispatch question: best library algorithm vs our best dense kernel (appended keys; the keys above are unchanged)
        std::printf("DENSE dtype=%s T=%d N=%d K=%d ldy=%d best_lt=%.4f ms %.2f TFLOPS | best_pfg=%s %.4f ms %.2f TFLOPS | wmma_generic=%s %.4f ms | pfg_vs_lt=%+.1f%% (negative: our kernel faster) verdict=%s\n",
                    s.bf16 ? "bf16" : "f16", s.t, s.n, s.k, s.ldy, best_lt, best_lt > 0 ? flop / best_lt / 1e9 : 0.0, pfg_name.empty() ? "none" : pfg_name.c_str(), pfg,
                    pfg > 0 ? flop / pfg / 1e9 : 0.0, wmma_name.empty() ? "none" : wmma_name.c_str(), wmma, best_lt > 0 && pfg > 0 ? (pfg / best_lt - 1.0) * 100.0 : 0.0,
                    best_lt <= 0 || pfg <= 0 ? "no_dense" :
#ifdef H2H_HAVE_DISPATCH
                    strata::prefill::pfdisp::decide(best_lt, pfg, o.margin_pct) == strata::prefill::pfdisp::Choice::Dense ? "dense" : "library"
#else
                    "unknown_no_pf_dispatch_header"
#endif
        );
#ifdef H2H_HAVE_DISPATCH
        if (best_lt > 0 && pfg > 0) {
            strata::prefill::pfdisp::Row dr;
            dr.shape.type = s.bf16 ? strata::prefill::hipblaslt::InputType::bf16 : strata::prefill::hipblaslt::InputType::f16;
            dr.shape.n = s.n; dr.shape.k = s.k; dr.shape.ldy = s.ldy; dr.shape.t = s.t;
            dr.choice = strata::prefill::pfdisp::decide(best_lt, pfg, o.margin_pct);
            dr.library_ms = best_lt; dr.dense_ms = pfg; dr.dense_kernel = pfg_name;
            dispatch_rows.push_back(dr);
        }
#endif
        std::fflush(stdout);
#ifdef H2H_HAVE_ROCBLAS
        if (rb) rocblas_destroy_handle(rb);
#endif
        (void) hipblasLtMatmulDescDestroy(mm); (void) hipblasLtMatrixLayoutDestroy(ad); (void) hipblasLtMatrixLayoutDestroy(bd); (void) hipblasLtMatrixLayoutDestroy(cd);
    }
    if (csv) std::fclose(csv);
    if (!o.dispatch_out.empty()) {
#ifdef H2H_HAVE_DISPATCH
        std::string arch(prop.gcnArchName);
        if (arch.find(':') != std::string::npos) arch.resize(arch.find(':'));   // as the engine's table key: gfx1100, no feature suffix
        const strata::prefill::pfdisp::TableKey key{arch, ltver};
        FILE* df = std::fopen(o.dispatch_out.c_str(), "w");
        if (!df) { std::fprintf(stderr, "cannot write %s\n", o.dispatch_out.c_str()); return 2; }
        const std::string text = strata::prefill::pfdisp::format_table(key, "h2h", dispatch_rows);
        std::fwrite(text.data(), 1, text.size(), df); std::fclose(df);
        std::printf("dispatch table %s: %zu rows (margin %.1f%%, arch %s, hipblaslt_version %d)\n", o.dispatch_out.c_str(), dispatch_rows.size(), o.margin_pct, arch.c_str(), ltver);
#else
        std::fprintf(stderr, "--dispatch-out needs -I engine/src/prefill (pf_dispatch.hpp not found at build time)\n"); return 2;
#endif
    }
    BC(hipblasLtDestroy(lt)); BC(hipblasDestroy(blas));
    std::printf("HL_H2H_DONE\n");
    return 0;
}
