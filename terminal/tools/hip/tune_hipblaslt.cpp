#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include "../../../engine/include/strata/kernels/bf16_bits.hpp"
#include "../../../engine/src/prefill/hipblaslt_names.hpp"   // T2: fnv1a64 / catalog_hash / hash16 (same function as engine and hl_h2h)
#include <hip/hip_version.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>

#include "tune_logic.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

namespace {
#define HIP_CHECK(call) do { const hipError_t e = (call); if (e != hipSuccess) { \
    std::fprintf(stderr, "HIP %s:%d: %s: %s\n", __FILE__, __LINE__, #call, hipGetErrorString(e)); std::exit(2); } } while (0)
#define BLAS_CHECK(call) do { const hipblasStatus_t e = (call); if (e != HIPBLAS_STATUS_SUCCESS) { \
    std::fprintf(stderr, "hipBLAS %s:%d: %s: status=%d\n", __FILE__, __LINE__, #call, (int)e); std::exit(2); } } while (0)
#define LT_CHECK(call) do { const hipblasStatus_t e = (call); if (e != HIPBLAS_STATUS_SUCCESS) { \
    std::fprintf(stderr, "hipBLASLt %s:%d: %s: status=%d\n", __FILE__, __LINE__, #call, (int)e); std::exit(2); } } while (0)

struct Buffer {
    void *p = nullptr;
    explicit Buffer(size_t bytes) { if (bytes) HIP_CHECK(hipMalloc(&p, bytes)); }
    ~Buffer() { if (p) (void)hipFree(p); }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
};
struct Events {
    hipEvent_t a = nullptr, b = nullptr;
    Events() { HIP_CHECK(hipEventCreate(&a)); HIP_CHECK(hipEventCreate(&b)); }
    ~Events() { if (a) (void)hipEventDestroy(a); if (b) (void)hipEventDestroy(b); }
};

struct Shape { int t, n, k, ldy; bool bf16; };
struct Options {
    size_t workspace = 32U * 1024U * 1024U;
    std::vector<Shape> shapes;
    std::vector<int> tokens{4096, 8192};
    std::string shapes_file, tuning_out;
    bool explicit_shapes = false;
    std::string format = "v1";   // --format v1|v2|v3: the table format --tuning-out writes (v1 = unchanged output)
    double alt_pct = 3.0;        // --alt-pct (v3): alternates are candidates within this percent of the winner's mean time
    // Opt-in extended modes (T4). Any of these options sets `extended`; without one the legacy run_case path runs unchanged.
    bool extended = false, all_algos = false, amd = false;
    size_t engine_ws = 32U * 1024U * 1024U;       // workspace the engine really provides (src/prefill/gemm.cu); a row needing more is never written
    int warm_ms = 1500, rot_mib = 256, iters = 20, reps = 5, halve_keep = 8;
    double min_margin_pct = 0.0;
    std::string prev_table;
    uint64_t seed = 12345;
};
struct Err { double rel_l2, max_abs; bool finite; size_t padding_writes; };
struct Best {
    Shape s;
    int heuristic_index, solution_id;
    size_t required_workspace, algo_workspace;
    float mean_ms;
    Err error;
    std::string solution, kernel, config;
    uint64_t sol_hash = 0, kern_hash = 0;   // T2 (v3): FNV-1a 64 of the solution / kernel name
    uint64_t alt[2] = {0, 0};               // T2 (v3): solution-name hashes of the ranked alternates (0 = none)
};
bool g_hash_fields = false;   // --format v3: append the hash fields at the END of candidate_json / best_json (other formats: output unchanged)

constexpr int WARMUPS = 2;
constexpr int REPS = 3;
constexpr int MAX_ALGOS = 16;
constexpr double REL_L2_TOL = 1e-4;
constexpr double MAX_ABS_TOL = 1e-2;
constexpr float PADDING_CANARY = 123456.25f;

const char *dtype(bool bf16) { return bf16 ? "bf16" : "f16"; }
const char *status_name(hipblasStatus_t s) {
    switch (s) {
        case HIPBLAS_STATUS_SUCCESS: return "success";
        case HIPBLAS_STATUS_NOT_SUPPORTED: return "not_supported";
        case HIPBLAS_STATUS_INVALID_VALUE: return "invalid_value";
        case HIPBLAS_STATUS_ARCH_MISMATCH: return "arch_mismatch";
        default: return "other";
    }
}
std::string json(const std::string &s) {
    std::ostringstream o; o << '"';
    for (unsigned char c : s) {
        if (c == '"') o << "\\\"";
        else if (c == '\\') o << "\\\\";
        else if (c == '\n') o << "\\n";
        else if (c == '\r') o << "\\r";
        else if (c == '\t') o << "\\t";
        else if (c < 0x20) o << "\\u" << std::hex << std::setw(4) << std::setfill('0') << (unsigned)c << std::dec;
        else o << (char)c;
    }
    o << '"'; return o.str();
}
std::string config_hex(const hipblasLtMatmulAlgo_t &algo) {
    std::ostringstream o; o << std::hex << std::setfill('0');
    for (uint8_t b : algo.data) o << std::setw(2) << (unsigned)b;
    return o.str();
}
uint16_t input_bits(float x, bool bf16) {
    if (bf16) return strata::kernels::bf16_from_f32(x);
    const __half half = __float2half_rn(x);
    uint16_t bits = 0;
    std::memcpy(&bits, &half, sizeof(bits));
    return bits;
}
void fill(std::vector<uint16_t> &v, uint32_t seed, bool bf16) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto &x : v) x = input_bits(dist(rng), bf16);
}
float time_call(hipStream_t stream, const std::function<void()> &f) {
    Events ev;
    HIP_CHECK(hipEventRecord(ev.a, stream));
    f();
    HIP_CHECK(hipEventRecord(ev.b, stream));
    HIP_CHECK(hipEventSynchronize(ev.b));
    HIP_CHECK(hipDeviceSynchronize());
    float ms = 0;
    HIP_CHECK(hipEventElapsedTime(&ms, ev.a, ev.b));
    return ms;
}
Err compare(const std::vector<float> &ref, const std::vector<float> &got, int n, int t, int ld) {
    long double d2 = 0, r2 = 0; double max_abs = 0; bool finite = true;
    for (int col = 0; col < t; ++col) for (int row = 0; row < n; ++row) {
        const size_t i = (size_t)col * ld + row;
        const double r = ref[i], g = got[i];
        if (!std::isfinite(r) || !std::isfinite(g)) { finite = false; continue; }
        const double d = g - r;
        if (!std::isfinite(d)) { finite = false; continue; }
        d2 += (long double)d * d; r2 += (long double)r * r;
        max_abs = std::max(max_abs, std::abs(d));
    }
    if (!finite) return {std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::infinity(), false, 0};
    return {std::sqrt((double)(d2 / std::max(r2, 1e-300L))), max_abs, true, 0};
}
size_t padding_writes(const std::vector<float> &got, int n, int t, int ld) {
    size_t writes = 0;
    for (int col = 0; col < t; ++col) for (int row = n; row < ld; ++row)
        if (got[(size_t)col * ld + row] != PADDING_CANARY) ++writes;
    return writes;
}
bool accuracy_ok(const Err &e) {
    return e.finite && e.padding_writes == 0 &&
           e.rel_l2 <= REL_L2_TOL && e.max_abs <= MAX_ABS_TOL;
}
std::vector<std::string> csv(const std::string &s) {
    std::vector<std::string> out; size_t b = 0;
    for (;;) {
        const size_t p = s.find(',', b);
        out.push_back(s.substr(b, p == std::string::npos ? p : p - b));
        if (p == std::string::npos) return out;
        b = p + 1;
    }
}
std::string hash_tail(const std::string &sol, const std::string &kernel) {
    if (!g_hash_fields) return "";
    return std::string(",\"solution_hash\":\"") + strata::prefill::hipblaslt::hash16(strata::prefill::hipblaslt::fnv1a64(sol)) +
           "\",\"kernel_hash\":\"" + strata::prefill::hipblaslt::hash16(strata::prefill::hipblaslt::fnv1a64(kernel)) + "\"";
}
int positive(const std::string &s, const char *label) {
    char *e = nullptr; const long v = std::strtol(s.c_str(), &e, 10);
    if (s.empty() || !e || *e || v < 1 || v > std::numeric_limits<int>::max()) {
        std::fprintf(stderr, "invalid %s: %s\n", label, s.c_str()); std::exit(2);
    }
    return (int)v;
}
void add(Options &o, bool bf16, int t, int n, int k, int ldy) {
    if (ldy < n) { std::fprintf(stderr, "ldy must be >= N\n"); std::exit(2); }
    o.shapes.push_back({t,n,k,ldy,bf16});
}
void add_shape(Options &o, const std::string &v) {
    const auto f = csv(v);
    if (f.size() != 3) { std::fprintf(stderr, "--shape expects T,N,K\n"); std::exit(2); }
    int t=positive(f[0],"T"), n=positive(f[1],"N"), k=positive(f[2],"K");
    add(o,false,t,n,k,n); add(o,true,t,n,k,n); o.explicit_shapes=true;
}
void add_case(Options &o, const std::string &v) {
    const auto f = csv(v);
    if (f.size()!=5 || (f[0]!="f16" && f[0]!="bf16")) {
        std::fprintf(stderr, "--case expects dtype,T,N,K,ldy\n"); std::exit(2);
    }
    add(o,f[0]=="bf16",positive(f[1],"T"),positive(f[2],"N"),positive(f[3],"K"),positive(f[4],"ldy"));
    o.explicit_shapes=true;
}
std::vector<int> parse_tokens(const std::string &s) {
    std::vector<int> out;
    for (const auto &x : csv(s)) out.push_back(positive(x,"token bucket"));
    return out;
}
void load_shapes(Options &o) {
    std::ifstream f(o.shapes_file);
    if (!f) { std::fprintf(stderr, "cannot open shapes file: %s\n",o.shapes_file.c_str()); std::exit(2); }
    const std::string text((std::istreambuf_iterator<char>(f)),{});
    const std::regex obj(R"(\{[^{}]*\})"), dtype_re(R"re("dtype"\s*:\s*"(f16|bf16)")re"),
        n_re(R"("N"\s*:\s*([0-9]+))"), k_re(R"("K"\s*:\s*([0-9]+))"),
        ld_re(R"("ldy"\s*:\s*([0-9]+))");
    int count=0;
    for (auto i=std::sregex_iterator(text.begin(),text.end(),obj); i!=std::sregex_iterator(); ++i) {
        const std::string item=i->str(); std::smatch d,n,k,ld;
        if (!std::regex_search(item,d,dtype_re) || !std::regex_search(item,n,n_re) ||
            !std::regex_search(item,k,k_re) || !std::regex_search(item,ld,ld_re)) continue;
        for (int t:o.tokens) add(o,d[1]=="bf16",t,positive(n[1],"N"),positive(k[1],"K"),positive(ld[1],"ldy"));
        ++count;
    }
    if (!count) { std::fprintf(stderr,"no dtype,N,K,ldy entries in %s\n",o.shapes_file.c_str()); std::exit(2); }
    o.explicit_shapes=true;
}
void usage(const char *p) {
    std::printf("Usage: %s [--workspace-mib N] [--shape T,N,K]... [--case dtype,T,N,K,ldy]...\n",p);
    std::printf("       [--shapes-file PATH [--tokens T1,T2,...]] [--tuning-out PATH]\n");
    std::printf("       [--format v1|v2|v3] [--alt-pct P]   (v3: name-keyed rows, STRATA_HIPBLASLT_NAMEKEY; default v1 = unchanged output)\n");
    std::printf("Defaults: original three shapes, f16+bf16, T=8192, workspace=32 MiB.\n");
    std::printf("Extended modes (opt-in; any of these options switches to the extended path, none = legacy output unchanged):\n");
    std::printf("       [--all-algos] [--measure legacy|amd] [--engine-ws-mib N=32] [--census]\n");
    std::printf("       amd timing: [--warm-ms 1500] [--rot-mib 256] [--iters 20] [--reps 5] [--halve-keep 8] [--seed 12345]\n");
    std::printf("       table stability: [--min-margin-pct P] [--prev-table FILE]\n");
}
Options options(int argc,char **argv) {
    Options o;
    for (int i=1;i<argc;++i) {
        std::string a=argv[i];
        auto next=[&]() -> std::string { if(i+1>=argc){std::fprintf(stderr,"missing option value\n");std::exit(2);} return argv[++i]; };
        if(a=="-h"||a=="--help"){usage(argv[0]);std::exit(0);}
        else if(a=="--workspace-mib"){
            std::string v=next(); char *e=nullptr; unsigned long long x=std::strtoull(v.c_str(),&e,10);
            if(v.empty()||!e||*e||x>std::numeric_limits<size_t>::max()/(1024ULL*1024ULL)){std::fprintf(stderr,"bad workspace MiB\n");std::exit(2);}
            o.workspace=(size_t)x*1024U*1024U;
        } else if(a=="--shape") add_shape(o,next());
        else if(a=="--case") add_case(o,next());
        else if(a=="--shapes-file"){o.shapes_file=next();o.explicit_shapes=true;}
        else if(a=="--tokens") o.tokens=parse_tokens(next());
        else if(a=="--tuning-out") o.tuning_out=next();
        else if(a=="--format"){
            o.format=next();
            if(o.format!="v1"&&o.format!="v2"&&o.format!="v3"){std::fprintf(stderr,"--format expects v1, v2 or v3\n");std::exit(2);}
        } else if(a=="--alt-pct"){
            std::string v=next(); char *e=nullptr; const double x=std::strtod(v.c_str(),&e);
            if(v.empty()||!e||*e||!(x>=0.0)||x>100.0){std::fprintf(stderr,"bad --alt-pct (0..100)\n");std::exit(2);}
            o.alt_pct=x;
        }
        else if(a=="--all-algos"){o.extended=true;o.all_algos=true;}
        else if(a=="--census") o.extended=true;
        else if(a=="--measure"){
            const std::string v=next();
            if(v=="amd")o.amd=true; else if(v!="legacy"){std::fprintf(stderr,"--measure expects legacy|amd\n");std::exit(2);}
            o.extended=true;
        }
        else if(a=="--engine-ws-mib"){o.engine_ws=(size_t)positive(next(),"engine ws MiB")*1024U*1024U;o.extended=true;}
        else if(a=="--warm-ms"){o.warm_ms=positive(next(),"warm ms");o.extended=true;}
        else if(a=="--rot-mib"){o.rot_mib=positive(next(),"rot MiB");o.extended=true;}
        else if(a=="--iters"){o.iters=positive(next(),"iters");o.extended=true;}
        else if(a=="--reps"){o.reps=positive(next(),"reps");o.extended=true;}
        else if(a=="--halve-keep"){o.halve_keep=positive(next(),"halve keep");o.extended=true;}
        else if(a=="--seed"){o.seed=(uint64_t)std::strtoull(next().c_str(),nullptr,10);o.extended=true;}
        else if(a=="--min-margin-pct"){
            const std::string v=next(); char *e=nullptr; const double x=std::strtod(v.c_str(),&e);
            if(v.empty()||!e||*e||!(x>=0.0)||x>50.0){std::fprintf(stderr,"--min-margin-pct expects 0..50\n");std::exit(2);}
            o.min_margin_pct=x;o.extended=true;
        }
        else if(a=="--prev-table"){o.prev_table=next();o.extended=true;}
        else {std::fprintf(stderr,"unknown option: %s\n",a.c_str());usage(argv[0]);std::exit(2);}
    }
    if(!o.shapes_file.empty()) load_shapes(o);
    if(!o.explicit_shapes) {
        struct DefaultShape { int n,k,ldy; bool bf16; };
        const DefaultShape defs[]={{10240,2560,10240,false},{320,10240,320,false},{2560,320,2560,false},
                                {10240,2560,10240,true},{320,10240,320,true},{2560,320,2560,true}};
        for(const auto &s:defs) add(o,s.bf16,8192,s.n,s.k,s.ldy);
    }
    if(o.shapes.empty()){std::fprintf(stderr,"no shapes requested\n");std::exit(2);}
    return o;
}
std::string arch_name(const char *s) {
    std::string a=s?s:"unknown"; size_t p=a.find(':'); if(p!=std::string::npos)a.resize(p); return a;
}
void emit_candidate(const Shape &s,size_t workspace,int h,int id,size_t req,size_t algows,float ms,const Err &error,
                    const std::string &arch,int version,const std::string &sol,const std::string &kernel,const std::string &config) {
    std::cout<<"candidate_json={\"device_arch\":"<<json(arch)<<",\"hipblaslt_version\":"<<version
      <<",\"dtype\":"<<json(dtype(s.bf16))<<",\"T\":"<<s.t<<",\"N\":"<<s.n<<",\"K\":"<<s.k<<",\"ldy\":"<<s.ldy
      <<",\"workspace_limit_bytes\":"<<workspace<<",\"heuristic_index\":"<<h<<",\"solution_id\":"<<id
      <<",\"required_workspace_bytes\":"<<req<<",\"algo_max_workspace_bytes\":"<<algows
      <<",\"finite\":"<<(error.finite?"true":"false")<<",\"padding_writes\":"<<error.padding_writes
      <<",\"relative_l2\":"<<std::setprecision(12)<<error.rel_l2<<",\"max_abs\":"<<error.max_abs
      <<",\"relative_l2_tolerance\":"<<REL_L2_TOL<<",\"max_abs_tolerance\":"<<MAX_ABS_TOL
      <<",\"mean_ms\":"<<std::setprecision(9)<<ms<<",\"solution_name\":"<<json(sol)
      <<",\"kernel_name\":"<<json(kernel)<<",\"algo_config_hex\":"<<json(config)<<hash_tail(sol,kernel)<<"}\n";
}
std::string alt_tail(const Best &b) {   // v3: ,"alt_hashes":["<hex16>",...]
    std::string s=",\"alt_hashes\":[";
    for(int i=0;i<2&&b.alt[i];++i) s+=std::string(i?",":"")+"\""+strata::prefill::hipblaslt::hash16(b.alt[i])+"\"";
    return s+"]";
}
void emit_best(const Best &b,size_t workspace,const std::string &arch,int version,int hipver) {
    const auto&s=b.s;
    std::cout<<"best_json={\"device_arch\":"<<json(arch)<<",\"hipblaslt_version\":"<<version
      <<",\"hip_runtime_version\":"<<hipver<<",\"dtype\":"<<json(dtype(s.bf16))
      <<",\"T\":"<<s.t<<",\"N\":"<<s.n<<",\"K\":"<<s.k<<",\"ldy\":"<<s.ldy
      <<",\"workspace_limit_bytes\":"<<workspace<<",\"heuristic_index\":"<<b.heuristic_index
      <<",\"solution_id\":"<<b.solution_id<<",\"required_workspace_bytes\":"<<b.required_workspace
      <<",\"algo_max_workspace_bytes\":"<<b.algo_workspace<<",\"mean_ms\":"<<std::setprecision(9)<<b.mean_ms
      <<",\"finite\":"<<(b.error.finite?"true":"false")<<",\"padding_writes\":"<<b.error.padding_writes
      <<",\"relative_l2\":"<<std::setprecision(12)<<b.error.rel_l2<<",\"max_abs\":"<<b.error.max_abs
      <<",\"relative_l2_tolerance\":"<<REL_L2_TOL<<",\"max_abs_tolerance\":"<<MAX_ABS_TOL
      <<",\"solution_name\":"<<json(b.solution)<<",\"kernel_name\":"<<json(b.kernel)
      <<",\"algo_config_hex\":"<<json(b.config)<<hash_tail(b.solution,b.kernel)<<(g_hash_fields?alt_tail(b):std::string())<<"}\n";
}

void run_case(hipblasHandle_t blas,hipblasLtHandle_t lt,const Shape&s,int case_id,size_t ws,hipStream_t stream,
              const std::string&arch,int version,int hipver,std::vector<Best>&bests,double alt_pct) {
    std::vector<strata::prefill::hipblaslt::AltCandidate> cands;   // T2: the accuracy-passing candidates, for the v3 alternates
    const size_t na=(size_t)s.k*s.n, nb=(size_t)s.k*s.t, out_elems=(size_t)s.ldy*s.t;
    const hipDataType it=s.bf16?HIP_R_16BF:HIP_R_16F;
    const hipblasOperation_t ta=HIPBLAS_OP_T,tb=HIPBLAS_OP_N;
    const int m=s.n,n=s.t,k=s.k,lda=s.k,ldb=s.k,ldc=s.ldy;
    const float alpha=1.f,beta=0.f;
    std::vector<uint16_t> ha(na),hb(nb);
    uint32_t seed=0x5A17C3U+(uint32_t)case_id*0x10001U+(s.bf16?0xB16U:0xF16U);
    fill(ha,seed,s.bf16);fill(hb,seed^0x9E3779B9U,s.bf16);
    Buffer da(na*sizeof(uint16_t)),db(nb*sizeof(uint16_t)),dc(out_elems*sizeof(float)),dy(out_elems*sizeof(float)),dws(ws);
    const std::vector<float> canary(out_elems,PADDING_CANARY);
    HIP_CHECK(hipMemcpyAsync(dc.p,canary.data(),out_elems*sizeof(float),hipMemcpyHostToDevice,stream));
    HIP_CHECK(hipMemcpyAsync(da.p,ha.data(),na*sizeof(uint16_t),hipMemcpyHostToDevice,stream));
    HIP_CHECK(hipMemcpyAsync(db.p,hb.data(),nb*sizeof(uint16_t),hipMemcpyHostToDevice,stream));
    HIP_CHECK(hipStreamSynchronize(stream));

    hipblasLtMatmulDesc_t op=nullptr;
    hipblasLtMatrixLayout_t ad=nullptr,bd=nullptr,cd=nullptr;
    hipblasLtMatmulPreference_t pref=nullptr;
    LT_CHECK(hipblasLtMatmulDescCreate(&op,HIPBLAS_COMPUTE_32F,HIP_R_32F));
    LT_CHECK(hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta)));
    LT_CHECK(hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_TRANSB,&tb,sizeof(tb)));
    LT_CHECK(hipblasLtMatrixLayoutCreate(&ad,it,s.k,s.n,lda));
    LT_CHECK(hipblasLtMatrixLayoutCreate(&bd,it,s.k,s.t,ldb));
    LT_CHECK(hipblasLtMatrixLayoutCreate(&cd,HIP_R_32F,s.n,s.t,ldc));
    LT_CHECK(hipblasLtMatmulPreferenceCreate(&pref));
    const uint64_t limit=ws;
    LT_CHECK(hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&limit,sizeof(limit)));

    BLAS_CHECK(hipblasSetStream(blas,stream));
    auto base=[&]{BLAS_CHECK(hipblasGemmEx(blas,ta,tb,m,n,k,&alpha,da.p,it,lda,db.p,it,ldb,&beta,dc.p,HIP_R_32F,ldc,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT));};
    for(int i=0;i<WARMUPS;++i){base();HIP_CHECK(hipDeviceSynchronize());}
    float base_ms[REPS]{};
    for(int i=0;i<REPS;++i)base_ms[i]=time_call(stream,base);
    std::vector<float> ref(out_elems);
    HIP_CHECK(hipMemcpyAsync(ref.data(),dc.p,out_elems*sizeof(float),hipMemcpyDeviceToHost,stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    const size_t baseline_padding=padding_writes(ref,s.n,s.t,s.ldy);
    std::printf("baseline dtype=%s T=%d N=%d K=%d ldy=%d padding_writes=%zu\n",dtype(s.bf16),s.t,s.n,s.k,s.ldy,baseline_padding);
    float base_mean=(base_ms[0]+base_ms[1]+base_ms[2])/REPS;

    hipblasLtMatmulHeuristicResult_t hs[MAX_ALGOS]{};
    int count=0;
    const hipblasStatus_t query=hipblasLtMatmulAlgoGetHeuristic(lt,op,ad,bd,cd,cd,pref,MAX_ALGOS,hs,&count);
    std::printf("case dtype=%s T=%d N=%d K=%d ldy=%d workspace_limit_bytes=%zu baseline=hipblasGemmEx rep1_ms=%.4f rep2_ms=%.4f rep3_ms=%.4f mean_ms=%.4f\n",
      dtype(s.bf16),s.t,s.n,s.k,s.ldy,ws,base_ms[0],base_ms[1],base_ms[2],base_mean);
    if(query!=HIPBLAS_STATUS_SUCCESS||count==0){
        std::printf("lt_unsupported dtype=%s T=%d N=%d K=%d ldy=%d status=%s(%d) heuristic_count=%d\n",
          dtype(s.bf16),s.t,s.n,s.k,s.ldy,status_name(query),(int)query,count);
    } else {
        int best_h=-1,best_id=-1; float best_ms=std::numeric_limits<float>::infinity();
        size_t best_req=0,best_maxws=0; std::string best_sol,best_kernel,best_config;
        Err best_error{std::numeric_limits<double>::infinity(),std::numeric_limits<double>::infinity(),false,0};
        for(int h=0;h<count;++h){
            if(hs[h].state!=HIPBLAS_STATUS_SUCCESS||hs[h].workspaceSize>ws){
                std::printf("lt_skip dtype=%s T=%d N=%d K=%d ldy=%d heuristic_index=%d status=%s(%d) required_workspace_bytes=%zu\n",
                  dtype(s.bf16),s.t,s.n,s.k,s.ldy,h,status_name(hs[h].state),(int)hs[h].state,hs[h].workspaceSize);
                continue;
            }
            auto algo=hs[h].algo;
            const int id=hipblaslt_ext::getIndexFromAlgo(algo);
            const std::string sol=hipblaslt_ext::getSolutionNameFromAlgo(lt,algo);
            const std::string kernel=hipblaslt_ext::getKernelNameFromAlgo(lt,algo);
            const std::string config=config_hex(algo);
            auto run=[&]{LT_CHECK(hipblasLtMatmul(lt,op,&alpha,da.p,ad,db.p,bd,&beta,dy.p,cd,dy.p,cd,&algo,dws.p,ws,stream));};

            HIP_CHECK(hipMemcpyAsync(dy.p,canary.data(),out_elems*sizeof(float),hipMemcpyHostToDevice,stream));
            HIP_CHECK(hipStreamSynchronize(stream));
            const hipblasStatus_t check_status=hipblasLtMatmul(lt,op,&alpha,da.p,ad,db.p,bd,&beta,dy.p,cd,dy.p,cd,&algo,dws.p,ws,stream);
            if(check_status!=HIPBLAS_STATUS_SUCCESS){
                std::printf("lt_unsupported dtype=%s T=%d N=%d K=%d ldy=%d heuristic_index=%d solution_id=%d status=%s(%d) phase=accuracy_check\n",
                  dtype(s.bf16),s.t,s.n,s.k,s.ldy,h,id,status_name(check_status),(int)check_status);continue;
            }
            HIP_CHECK(hipStreamSynchronize(stream));
            std::vector<float> checked_y(out_elems);
            HIP_CHECK(hipMemcpyAsync(checked_y.data(),dy.p,out_elems*sizeof(float),hipMemcpyDeviceToHost,stream));
            HIP_CHECK(hipStreamSynchronize(stream));
            Err error=compare(ref,checked_y,s.n,s.t,s.ldy);
            error.padding_writes=padding_writes(checked_y,s.n,s.t,s.ldy);
            if(!accuracy_ok(error)){
                std::printf("lt_reject dtype=%s T=%d N=%d K=%d ldy=%d heuristic_index=%d solution_id=%d finite=%s relative_l2=%.12g relative_l2_tolerance=%.3g max_abs=%.12g max_abs_tolerance=%.3g padding_writes=%zu reason=accuracy_gate\n",
                  dtype(s.bf16),s.t,s.n,s.k,s.ldy,h,id,error.finite?"true":"false",
                  error.rel_l2,REL_L2_TOL,error.max_abs,MAX_ABS_TOL,error.padding_writes);continue;
            }

            bool failed=false;
            for(int i=0;i<WARMUPS;++i){
                const hipblasStatus_t st=hipblasLtMatmul(lt,op,&alpha,da.p,ad,db.p,bd,&beta,dy.p,cd,dy.p,cd,&algo,dws.p,ws,stream);
                if(st!=HIPBLAS_STATUS_SUCCESS){
                    std::printf("lt_unsupported dtype=%s T=%d N=%d K=%d ldy=%d heuristic_index=%d solution_id=%d status=%s(%d)\n",
                      dtype(s.bf16),s.t,s.n,s.k,s.ldy,h,id,status_name(st),(int)st);failed=true;break;
                }
                HIP_CHECK(hipDeviceSynchronize());
            }
            if(failed)continue;
            float ms[REPS]{};
            for(int i=0;i<REPS;++i)ms[i]=time_call(stream,run);
            const float mean=(ms[0]+ms[1]+ms[2])/REPS;
            std::printf("lt dtype=%s T=%d N=%d K=%d ldy=%d heuristic_index=%d solution_id=%d solution=%s kernel=%s algo_config_hex=%s required_workspace_bytes=%zu algo_max_workspace_bytes=%zu finite=%s relative_l2=%.12g max_abs=%.12g padding_writes=%zu rep1_ms=%.4f rep2_ms=%.4f rep3_ms=%.4f mean_ms=%.4f\n",
              dtype(s.bf16),s.t,s.n,s.k,s.ldy,h,id,sol.c_str(),kernel.c_str(),config.c_str(),hs[h].workspaceSize,algo.max_workspace_bytes,
              error.finite?"true":"false",error.rel_l2,error.max_abs,error.padding_writes,ms[0],ms[1],ms[2],mean);
            emit_candidate(s,ws,h,id,hs[h].workspaceSize,algo.max_workspace_bytes,mean,error,arch,version,sol,kernel,config);
            cands.push_back({mean,(size_t)hs[h].workspaceSize,strata::prefill::hipblaslt::fnv1a64(sol)});
            if(mean<best_ms){
                best_h=h;best_id=id;best_ms=mean;best_req=hs[h].workspaceSize;best_maxws=algo.max_workspace_bytes;
                best_sol=sol;best_kernel=kernel;best_config=config;best_error=error;
            }
        }
        if(best_h<0)std::printf("lt_unsupported dtype=%s T=%d N=%d K=%d ldy=%d status=no_valid_heuristics heuristic_count=%d\n",
                                dtype(s.bf16),s.t,s.n,s.k,s.ldy,count);
        else{
            Best b{s,best_h,best_id,best_req,best_maxws,best_ms,best_error,best_sol,best_kernel,best_config};
            b.sol_hash=strata::prefill::hipblaslt::fnv1a64(best_sol);b.kern_hash=strata::prefill::hipblaslt::fnv1a64(best_kernel);
            strata::prefill::hipblaslt::rank_alternates(b.sol_hash,best_ms,cands,alt_pct,ws,b.alt);   // T2 (v3): ranked fallbacks within alt_pct
            bests.push_back(b);
            std::printf("lt_best dtype=%s T=%d N=%d K=%d ldy=%d heuristic_index=%d solution_id=%d solution=%s kernel=%s algo_config_hex=%s required_workspace_bytes=%zu algo_max_workspace_bytes=%zu mean_ms=%.4f speedup_vs_blas=%.4fx finite=%s relative_l2=%.9g max_abs=%.9g padding_writes=%zu\n",
              dtype(s.bf16),s.t,s.n,s.k,s.ldy,best_h,best_id,best_sol.c_str(),best_kernel.c_str(),best_config.c_str(),best_req,best_maxws,best_ms,base_mean/best_ms,
              best_error.finite?"true":"false",best_error.rel_l2,best_error.max_abs,best_error.padding_writes);
            emit_best(b,ws,arch,version,hipver);
        }
    }
    (void)hipblasLtMatmulPreferenceDestroy(pref);
    (void)hipblasLtMatrixLayoutDestroy(cd);(void)hipblasLtMatrixLayoutDestroy(bd);(void)hipblasLtMatrixLayoutDestroy(ad);
    (void)hipblasLtMatmulDescDestroy(op);
}
std::string mt_tag(const std::string &name){   // human-only "MT96x96x32" tag of a V3 row's comment
    std::smatch m; static const std::regex re(R"(MT[0-9]+x[0-9]+x[0-9]+)");
    return std::regex_search(name,m,re)?m.str():std::string("-");
}
void tuning_file(const std::string &path,const std::string &arch,int version,const std::vector<Best>&rows,
                 const std::string &format,uint64_t cat_bf16,uint64_t cat_f16){
    if(path.empty())return;
    std::ofstream f(path);
    if(!f){std::fprintf(stderr,"cannot write tuning output: %s\n",path.c_str());std::exit(2);}
    f<<"# solution IDs are scoped to this hipBLASLt version and device architecture\n";
    if(format=="v3"){
        using namespace strata::prefill::hipblaslt;
        f<<"# V3: rows keyed by the SOLUTION-name hash (FNV-1a 64, hipblaslt_names.hpp); cat_* = catalog fingerprint of getAllAlgos per dtype\n";
        f<<"STRATA_HIPBLASLT_TUNING_V3 "<<arch<<" "<<version<<" cat_bf16="<<hash16(cat_bf16)<<" cat_f16="<<hash16(cat_f16)<<"\n";
        for(const auto &b:rows){
            f<<dtype(b.s.bf16)<<" "<<b.s.n<<" "<<b.s.k<<" "<<b.s.ldy<<" "<<b.s.t<<" "<<b.solution_id<<" "<<b.required_workspace<<" "
             <<hash16(b.sol_hash)<<" "<<hash16(b.kern_hash);
            for(int i=0;i<2&&b.alt[i];++i)f<<" "<<hash16(b.alt[i]);
            f<<"   # "<<mt_tag(b.solution)<<"\n";
        }
        return;
    }
    if(format=="v2"){
        f<<"STRATA_HIPBLASLT_TUNING_V2 "<<arch<<" "<<version<<"\n";
        for(const auto &b:rows)f<<dtype(b.s.bf16)<<" "<<b.s.n<<" "<<b.s.k<<" "<<b.s.ldy<<" "<<b.s.t<<" "<<b.solution_id<<" "<<b.kernel<<"\n";
        return;
    }
    f<<"STRATA_HIPBLASLT_TUNING_V1 "<<arch<<" "<<version<<"\n";
    for(const auto &b:rows)f<<dtype(b.s.bf16)<<" "<<b.s.n<<" "<<b.s.k<<" "<<b.s.ldy<<" "<<b.s.t<<" "<<b.solution_id<<"\n";
}
// T2 (v3): FNV-1a 64 over the sorted solution-name hashes of getAllAlgos(TN, in=dtype, C/D=f32, compute32F) = the catalog fingerprint
uint64_t catalog_fingerprint(hipblasLtHandle_t lt,bool bf16,size_t*count){
    const hipDataType t=bf16?HIP_R_16BF:HIP_R_16F;
    std::vector<hipblasLtMatmulHeuristicResult_t> all;
    LT_CHECK(hipblaslt_ext::getAllAlgos(lt,hipblaslt_ext::GemmType::HIPBLASLT_GEMM,HIPBLAS_OP_T,HIPBLAS_OP_N,t,t,HIP_R_32F,HIP_R_32F,HIPBLAS_COMPUTE_32F,all));
    std::vector<strata::prefill::hipblaslt::AlgoInfo> info;
    for(auto &r:all){
        strata::prefill::hipblaslt::AlgoInfo a;
        a.index=hipblaslt_ext::getIndexFromAlgo(r.algo);
        a.sol_hash=strata::prefill::hipblaslt::fnv1a64(hipblaslt_ext::getSolutionNameFromAlgo(lt,r.algo));
        info.push_back(std::move(a));
    }
    if(count)*count=info.size();
    return strata::prefill::hipblaslt::catalog_hash(info);
}
// ---------------------------------------------------------------------------------------------------------------------------------------------
// T4 extended path (opt-in; see the options above). Never entered unless an extended option was given, so the legacy run_case above is untouched.
//   * candidates = heuristic list (+ getAllAlgos filtered by matmulIsAlgoSupported with --all-algos) under the search workspace cap
//   * accuracy gate on the device (k_err / k_pad), no copy of the output to the host
//   * --measure legacy: 2 warm-up calls + 3 single-call event timings, mean (as before, one buffer set)
//     --measure amd:    clock-ramp warm-up, rotating operand sets, batches of --iters calls, --reps shuffled interleaved reps, median, successive halving
//   * row choice: fastest candidate that fits the ENGINE workspace (--engine-ws-mib); --min-margin-pct keeps the incumbent of --prev-table on a near tie
// Split-K (GSU > 1) solutions are NOT excluded: they compete whenever the library lists them and their workspace fits the cap, exactly as in the legacy path.
// The tool only chooses solutions; it changes no kernel and no arithmetic of the engine.
__global__ void k_err(const float *ref, const float *got, int n, int ld, int t, double *part_d2, double *part_r2, float *part_max, int *part_bad) {
    __shared__ double sd[256], sr[256];
    __shared__ float sm[256];
    __shared__ int sb[256];
    double d2 = 0, r2 = 0; float mx = 0; int bad = 0;
    const size_t total = (size_t)n * t;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const size_t col = i / n, row = i % n;
        const size_t idx = col * ld + row;
        const float r = ref[idx], g = got[idx];
        const float d = g - r;
        if (!isfinite(r) || !isfinite(g)) { bad = 1; continue; }
        d2 += (double)d * d; r2 += (double)r * r; mx = fmaxf(mx, fabsf(d));
    }
    sd[threadIdx.x] = d2; sr[threadIdx.x] = r2; sm[threadIdx.x] = mx; sb[threadIdx.x] = bad;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) {
            sd[threadIdx.x] += sd[threadIdx.x + s]; sr[threadIdx.x] += sr[threadIdx.x + s];
            sm[threadIdx.x] = fmaxf(sm[threadIdx.x], sm[threadIdx.x + s]); sb[threadIdx.x] |= sb[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { part_d2[blockIdx.x] = sd[0]; part_r2[blockIdx.x] = sr[0]; part_max[blockIdx.x] = sm[0]; part_bad[blockIdx.x] = sb[0]; }
}
__global__ void k_fill(float *p, size_t n, float v) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = v;
}
// number of padding elements (rows n..ld-1 of every column) that differ from the canary
__global__ void k_pad(const float *y, int n, int ld, int t, float canary, unsigned long long *cnt) {
    const size_t w = (size_t)(ld - n), total = w * t;
    unsigned long long local = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const size_t col = i / w, row = (size_t)n + i % w;
        if (y[col * ld + row] != canary) ++local;
    }
    if (local) atomicAdd(cnt, local);
}

struct ErrBufs {
    static constexpr int blocks = 1024;
    double *d2 = nullptr, *r2 = nullptr; float *mx = nullptr; int *bad = nullptr; unsigned long long *pad = nullptr;
    ErrBufs() {
        HIP_CHECK(hipMalloc((void **)&d2, blocks * sizeof(double))); HIP_CHECK(hipMalloc((void **)&r2, blocks * sizeof(double)));
        HIP_CHECK(hipMalloc((void **)&mx, blocks * sizeof(float))); HIP_CHECK(hipMalloc((void **)&bad, blocks * sizeof(int)));
        HIP_CHECK(hipMalloc((void **)&pad, sizeof(unsigned long long)));
    }
    ~ErrBufs() { (void)hipFree(d2); (void)hipFree(r2); (void)hipFree(mx); (void)hipFree(bad); (void)hipFree(pad); }
    ErrBufs(const ErrBufs &) = delete;
    ErrBufs &operator=(const ErrBufs &) = delete;
    // padding writes of `y` (canary elsewhere) and, when ref != null, the error of y against ref
    Err measure(const float *ref, const float *y, const Shape &s, hipStream_t st) {
        unsigned long long padn = 0;
        if (s.ldy > s.n) {
            HIP_CHECK(hipMemsetAsync(pad, 0, sizeof(unsigned long long), st));
            hipLaunchKernelGGL(k_pad, dim3(1024), dim3(256), 0, st, y, s.n, s.ldy, s.t, PADDING_CANARY, pad);
            HIP_CHECK(hipMemcpyAsync(&padn, pad, sizeof(padn), hipMemcpyDeviceToHost, st));
            HIP_CHECK(hipStreamSynchronize(st));
        }
        if (!ref) return {0, 0, true, (size_t)padn};
        hipLaunchKernelGGL(k_err, dim3(blocks), dim3(256), 0, st, ref, y, s.n, s.ldy, s.t, d2, r2, mx, bad);
        std::vector<double> h1(blocks), h2(blocks); std::vector<float> h3(blocks); std::vector<int> h4(blocks);
        HIP_CHECK(hipMemcpyAsync(h1.data(), d2, blocks * sizeof(double), hipMemcpyDeviceToHost, st));
        HIP_CHECK(hipMemcpyAsync(h2.data(), r2, blocks * sizeof(double), hipMemcpyDeviceToHost, st));
        HIP_CHECK(hipMemcpyAsync(h3.data(), mx, blocks * sizeof(float), hipMemcpyDeviceToHost, st));
        HIP_CHECK(hipMemcpyAsync(h4.data(), bad, blocks * sizeof(int), hipMemcpyDeviceToHost, st));
        HIP_CHECK(hipStreamSynchronize(st));
        double sd = 0, sr = 0; float m = 0; int b = 0;
        for (int i = 0; i < blocks; ++i) { sd += h1[i]; sr += h2[i]; m = std::max(m, h3[i]); b |= h4[i]; }
        if (b) return {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(), false, (size_t)padn};
        return {std::sqrt(sd / std::max(sr, 1e-300)), (double)m, true, (size_t)padn};
    }
};

struct ExtCand {
    hipblasLtMatmulAlgo_t algo{};
    int h = -1, id = -1;
    size_t req = 0;
    std::string sol, kernel, config;
    Err err{};
    bool ok = false;               // passed the accuracy gate and ran
    bool timed = false;            // survived successive halving (amd) / always (legacy)
    double pass1_ms = 0, ms = 0;
};

struct ExtState {
    bool ramped = false;
    double t_warm = 0, t_check = 0, t_cand = 0, t_total = 0;
    int cases = 0, non_top16 = 0, kept_incumbent = 0, needs_more_ws = 0;
    std::map<tune_logic::PrevKey, int> prev;
};
double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

void run_case_ex(hipblasHandle_t blas, hipblasLtHandle_t lt, const Shape &s, int case_id, const Options &o, hipStream_t stream,
                 const std::string &arch, int version, int hipver, std::vector<Best> &bests, ExtState &st) {
    const double t_case0 = now_s();
    const size_t ws = o.workspace;
    const size_t na = (size_t)s.k * s.n, nb = (size_t)s.k * s.t, out_elems = (size_t)s.ldy * s.t;
    const hipDataType it = s.bf16 ? HIP_R_16BF : HIP_R_16F;
    const hipblasOperation_t ta = HIPBLAS_OP_T, tb = HIPBLAS_OP_N;
    const int m = s.n, n = s.t, k = s.k, lda = s.k, ldb = s.k, ldc = s.ldy;
    const float alpha = 1.f, beta = 0.f;
    const char *dt = dtype(s.bf16);

    // rotating operand sets: footprint >= --rot-mib (amd mode only), capped at 8 sets and by free memory
    const size_t set_bytes = (na + nb) * sizeof(uint16_t);
    size_t free_b = 0, total_b = 0;
    HIP_CHECK(hipMemGetInfo(&free_b, &total_b));
    const size_t fixed = out_elems * sizeof(float) * 2 + ws + (64U << 20);
    if (fixed + set_bytes > free_b / 10 * 9) {
        std::printf("lt_skip_case dtype=%s T=%d N=%d K=%d ldy=%d reason=memory needs_gib=%.2f free_gib=%.2f\n", dt, s.t, s.n, s.k, s.ldy,
                    (double)(fixed + set_bytes) / 1073741824.0, (double)free_b / 1073741824.0);
        return;
    }
    const int nrot = o.amd ? tune_logic::rotation_sets(set_bytes, (size_t)o.rot_mib << 20, 8, fixed, free_b) : 1;

    std::vector<uint16_t> ha(na), hb(nb);
    const uint32_t seed = 0x5A17C3U + (uint32_t)case_id * 0x10001U + (s.bf16 ? 0xB16U : 0xF16U);
    fill(ha, seed, s.bf16); fill(hb, seed ^ 0x9E3779B9U, s.bf16);
    std::vector<std::unique_ptr<Buffer>> da, db;
    for (int r = 0; r < nrot; ++r) {
        da.emplace_back(new Buffer(na * sizeof(uint16_t))); db.emplace_back(new Buffer(nb * sizeof(uint16_t)));
        HIP_CHECK(hipMemcpyAsync(da.back()->p, ha.data(), na * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(db.back()->p, hb.data(), nb * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
    }
    HIP_CHECK(hipStreamSynchronize(stream));
    std::vector<uint16_t>().swap(ha); std::vector<uint16_t>().swap(hb);
    Buffer ref(out_elems * sizeof(float)), dy(out_elems * sizeof(float)), dws(ws);
    ErrBufs eb;
    auto canary = [&](Buffer &b) {
        hipLaunchKernelGGL(k_fill, dim3(2048), dim3(256), 0, stream, (float *)b.p, out_elems, PADDING_CANARY);
        HIP_CHECK(hipGetLastError());
    };

    hipblasLtMatmulDesc_t op = nullptr;
    hipblasLtMatrixLayout_t ad = nullptr, bd = nullptr, cd = nullptr;
    hipblasLtMatmulPreference_t pref = nullptr;
    LT_CHECK(hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F));
    LT_CHECK(hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    LT_CHECK(hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    LT_CHECK(hipblasLtMatrixLayoutCreate(&ad, it, s.k, s.n, lda));
    LT_CHECK(hipblasLtMatrixLayoutCreate(&bd, it, s.k, s.t, ldb));
    LT_CHECK(hipblasLtMatrixLayoutCreate(&cd, HIP_R_32F, s.n, s.t, ldc));
    LT_CHECK(hipblasLtMatmulPreferenceCreate(&pref));
    const uint64_t limit = ws;
    LT_CHECK(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &limit, sizeof(limit)));
    BLAS_CHECK(hipblasSetStream(blas, stream));

    std::vector<ExtCand> cands;
    // ci < 0 = the hipblasGemmEx baseline (writes `out`), else candidate ci (writes dy); r = rotation set
    auto run = [&](int ci, int r, void *out) -> bool {
        if (ci < 0)
            return hipblasGemmEx(blas, ta, tb, m, n, k, &alpha, da[(size_t)r]->p, it, lda, db[(size_t)r]->p, it, ldb, &beta, out, HIP_R_32F, ldc,
                                 HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT) == HIPBLAS_STATUS_SUCCESS;
        return hipblasLtMatmul(lt, op, &alpha, da[(size_t)r]->p, ad, db[(size_t)r]->p, bd, &beta, out, cd, out, cd, &cands[(size_t)ci].algo, dws.p, ws, stream) ==
               HIPBLAS_STATUS_SUCCESS;
    };

    // ---- baseline = reference result (+ padding canary of the baseline)
    const double t_chk0 = now_s();
    canary(ref);
    HIP_CHECK(hipStreamSynchronize(stream));
    if (!run(-1, 0, ref.p)) { std::fprintf(stderr, "baseline hipblasGemmEx failed\n"); std::exit(2); }
    HIP_CHECK(hipStreamSynchronize(stream));
    const size_t baseline_padding = eb.measure(nullptr, (const float *)ref.p, s, stream).padding_writes;
    std::printf("baseline dtype=%s T=%d N=%d K=%d ldy=%d padding_writes=%zu\n", dt, s.t, s.n, s.k, s.ldy, baseline_padding);
    st.t_check += now_s() - t_chk0;

    // ---- candidates
    int heur_ok = 0, all_n = 0;
    std::map<int, int> seen;   // solution id -> index in cands
    {
        const int req = o.all_algos ? 64 : MAX_ALGOS;
        std::vector<hipblasLtMatmulHeuristicResult_t> hs((size_t)req);
        int count = 0;
        const hipblasStatus_t query = hipblasLtMatmulAlgoGetHeuristic(lt, op, ad, bd, cd, cd, pref, req, hs.data(), &count);
        if (query != HIPBLAS_STATUS_SUCCESS) count = 0;
        for (int h = 0; h < count; ++h) {
            if (hs[(size_t)h].state != HIPBLAS_STATUS_SUCCESS || !tune_logic::within_cap(hs[(size_t)h].workspaceSize, ws)) {
                std::printf("lt_skip dtype=%s T=%d N=%d K=%d ldy=%d heuristic_index=%d status=%s(%d) required_workspace_bytes=%zu\n", dt, s.t, s.n, s.k, s.ldy, h,
                            status_name(hs[(size_t)h].state), (int)hs[(size_t)h].state, hs[(size_t)h].workspaceSize);
                continue;
            }
            ++heur_ok;
            ExtCand c; c.algo = hs[(size_t)h].algo; c.h = h; c.id = hipblaslt_ext::getIndexFromAlgo(c.algo); c.req = hs[(size_t)h].workspaceSize;
            if (seen.count(c.id)) continue;
            seen[c.id] = (int)cands.size();
            cands.push_back(c);
        }
        if (query != HIPBLAS_STATUS_SUCCESS)
            std::printf("lt_unsupported dtype=%s T=%d N=%d K=%d ldy=%d status=%s(%d) heuristic_count=%d\n", dt, s.t, s.n, s.k, s.ldy, status_name(query), (int)query, count);
        if (o.all_algos) {
            std::vector<hipblasLtMatmulHeuristicResult_t> all;
            const hipblasStatus_t gs = hipblaslt_ext::getAllAlgos(lt, hipblaslt_ext::GemmType::HIPBLASLT_GEMM, ta, tb, it, it, HIP_R_32F, HIP_R_32F, HIPBLAS_COMPUTE_32F, all);
            if (gs != HIPBLAS_STATUS_SUCCESS) std::printf("lt_unsupported dtype=%s T=%d N=%d K=%d ldy=%d status=%s(%d) phase=getAllAlgos\n", dt, s.t, s.n, s.k, s.ldy, status_name(gs), (int)gs);
            else {
                all_n = (int)all.size();
                for (auto &r : all) {
                    hipblasLtMatmulAlgo_t a2 = r.algo;
                    const int id = hipblaslt_ext::getIndexFromAlgo(a2);
                    if (seen.count(id)) continue;
                    size_t need = 0;
                    if (hipblaslt_ext::matmulIsAlgoSupported(lt, op, &alpha, ad, bd, &beta, cd, cd, a2, need) != HIPBLAS_STATUS_SUCCESS) continue;
                    if (!tune_logic::within_cap(need, ws)) continue;
                    ExtCand c; c.algo = a2; c.h = -1; c.id = id; c.req = need;
                    seen[id] = (int)cands.size();
                    cands.push_back(c);
                }
            }
        }
        for (auto &c : cands) {
            c.sol = hipblaslt_ext::getSolutionNameFromAlgo(lt, c.algo);
            c.kernel = hipblaslt_ext::getKernelNameFromAlgo(lt, c.algo);
            c.config = config_hex(c.algo);
        }
        std::printf("lt_census dtype=%s T=%d N=%d K=%d ldy=%d heuristic=%d all=%d supported=%zu\n", dt, s.t, s.n, s.k, s.ldy, heur_ok, all_n, cands.size());
    }

    // ---- accuracy gate (device side) for every candidate
    const double t_gate0 = now_s();
    for (size_t ci = 0; ci < cands.size(); ++ci) {
        ExtCand &c = cands[ci];
        canary(dy);
        HIP_CHECK(hipStreamSynchronize(stream));
        if (!run((int)ci, 0, dy.p)) {
            std::printf("lt_unsupported dtype=%s T=%d N=%d K=%d ldy=%d heuristic_index=%d solution_id=%d status=launch_failed phase=accuracy_check\n", dt, s.t, s.n, s.k, s.ldy, c.h, c.id);
            continue;
        }
        HIP_CHECK(hipStreamSynchronize(stream));
        c.err = eb.measure((const float *)ref.p, (const float *)dy.p, s, stream);
        if (!accuracy_ok(c.err)) {
            std::printf("lt_reject dtype=%s T=%d N=%d K=%d ldy=%d heuristic_index=%d solution_id=%d finite=%s relative_l2=%.12g relative_l2_tolerance=%.3g max_abs=%.12g max_abs_tolerance=%.3g padding_writes=%zu reason=accuracy_gate\n",
                        dt, s.t, s.n, s.k, s.ldy, c.h, c.id, c.err.finite ? "true" : "false", c.err.rel_l2, REL_L2_TOL, c.err.max_abs, MAX_ABS_TOL, c.err.padding_writes);
            continue;
        }
        c.ok = true;
    }
    st.t_check += now_s() - t_gate0;

    // ---- timing
    hipEvent_t e0, e1;
    HIP_CHECK(hipEventCreate(&e0)); HIP_CHECK(hipEventCreate(&e1));
    // ms per call of one batch of `iters` calls over `nr` rotation sets; < 0 when a call was refused
    auto batch = [&](int ci, int iters, int nr) -> double {
        HIP_CHECK(hipEventRecord(e0, stream));
        bool good = true;
        for (int i = 0; i < iters; ++i) good = run(ci, i % nr, ci < 0 ? dy.p : dy.p) && good;
        HIP_CHECK(hipEventRecord(e1, stream));
        HIP_CHECK(hipEventSynchronize(e1));
        float ms = 0; HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
        return good ? (double)ms / iters : -1.0;
    };
    const double t_time0 = now_s();
    double base_ms = 0;
    if (o.amd) {
        // clock ramp: the heaviest loop we have (the baseline) for --warm-ms; the first case of the process warms 8000 ms
        const double t_w0 = now_s();
        const double warm_s = (st.ramped ? o.warm_ms : std::max(o.warm_ms, 8000)) / 1000.0;
        st.ramped = true;
        while (now_s() - t_w0 < warm_s) { for (int i = 0; i < 4; ++i) (void)run(-1, i % nrot, dy.p); HIP_CHECK(hipStreamSynchronize(stream)); }
        st.t_warm += now_s() - t_w0;
        // pass 1: every candidate a few calls (successive halving), keep the best --halve-keep (all when fewer); the incumbent always stays
        std::vector<size_t> alive;
        for (size_t ci = 0; ci < cands.size(); ++ci) if (cands[ci].ok) alive.push_back(ci);
        const int inc_id = [&] { auto f = st.prev.find({dt, s.n, s.k, s.ldy, s.t}); return f == st.prev.end() ? -1 : f->second; }();
        if ((int)alive.size() > o.halve_keep) {
            std::vector<double> p1;
            for (size_t ci : alive) {
                (void)run((int)ci, 0, dy.p); HIP_CHECK(hipStreamSynchronize(stream));
                const double ms = batch((int)ci, 3, nrot);
                cands[ci].pass1_ms = ms; p1.push_back(ms < 0 ? std::numeric_limits<double>::infinity() : ms);
            }
            const auto keep = tune_logic::halving_select(p1, (size_t)o.halve_keep);
            std::vector<size_t> next;
            for (size_t j = 0; j < alive.size(); ++j) {
                const bool kept = std::find(keep.begin(), keep.end(), j) != keep.end();
                if (kept || cands[alive[j]].id == inc_id) next.push_back(alive[j]);
                else std::printf("lt_halved dtype=%s T=%d N=%d K=%d ldy=%d heuristic_index=%d solution_id=%d pass1_ms=%.4f\n", dt, s.t, s.n, s.k, s.ldy, cands[alive[j]].h, cands[alive[j]].id, p1[j]);
            }
            alive = next;
        }
        // pass 2: entries = baseline (-1) + survivors, shuffled per rep with the fixed seed, median of the batch means
        std::vector<int> ents{-1};
        for (size_t ci : alive) ents.push_back((int)ci);
        std::vector<std::vector<double>> times(ents.size());
        std::vector<bool> failed(ents.size(), false);
        for (int rep = 0; rep < o.reps; ++rep) {
            const auto order = tune_logic::shuffled_order(ents.size(), o.seed ^ (0x9E3779B97F4A7C15ULL * (uint64_t)(case_id + 1)), rep);
            for (size_t e : order) {
                if (failed[e]) continue;
                (void)run(ents[e], 0, dy.p); (void)run(ents[e], 1 % nrot, dy.p); HIP_CHECK(hipStreamSynchronize(stream));
                const double ms = batch(ents[e], o.iters, nrot);
                if (ms < 0) failed[e] = true; else times[e].push_back(ms);
            }
        }
        base_ms = tune_logic::median(times[0]);
        for (size_t e = 1; e < ents.size(); ++e) {
            ExtCand &c = cands[(size_t)ents[e]];
            if (failed[e] || times[e].empty()) {
                c.ok = false;
                std::printf("lt_unsupported dtype=%s T=%d N=%d K=%d ldy=%d heuristic_index=%d solution_id=%d status=run_failed phase=timing\n", dt, s.t, s.n, s.k, s.ldy, c.h, c.id);
                continue;
            }
            c.ms = tune_logic::median(times[e]); c.timed = true;
        }
        for (auto &c : cands) if (c.ok && !c.timed) c.ok = false;   // halved out
    } else {
        // legacy timing: 2 warm-up calls and 3 single-call timings on ONE buffer set, mean of 3
        std::vector<double> bt;
        (void)run(-1, 0, dy.p); (void)run(-1, 0, dy.p); HIP_CHECK(hipStreamSynchronize(stream));
        for (int i = 0; i < REPS; ++i) bt.push_back(batch(-1, 1, 1));
        base_ms = (bt[0] + bt[1] + bt[2]) / REPS;
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            ExtCand &c = cands[ci];
            if (!c.ok) continue;
            (void)run((int)ci, 0, dy.p); (void)run((int)ci, 0, dy.p); HIP_CHECK(hipStreamSynchronize(stream));
            double sum = 0; bool good = true;
            for (int i = 0; i < REPS; ++i) { const double ms = batch((int)ci, 1, 1); if (ms < 0) good = false; sum += ms; }
            if (!good) { c.ok = false; std::printf("lt_unsupported dtype=%s T=%d N=%d K=%d ldy=%d heuristic_index=%d solution_id=%d status=run_failed phase=timing\n", dt, s.t, s.n, s.k, s.ldy, c.h, c.id); continue; }
            c.ms = sum / REPS; c.timed = true;
        }
    }
    HIP_CHECK(hipEventDestroy(e0)); HIP_CHECK(hipEventDestroy(e1));
    st.t_cand += now_s() - t_time0;

    // ---- report and row choice
    std::printf("case dtype=%s T=%d N=%d K=%d ldy=%d workspace_limit_bytes=%zu engine_workspace_bytes=%zu baseline=hipblasGemmEx measure=%s nrot=%d iters=%d reps=%d mean_ms=%.4f\n",
                dt, s.t, s.n, s.k, s.ldy, ws, o.engine_ws, o.amd ? "amd" : "legacy", nrot, o.amd ? o.iters : 1, o.amd ? o.reps : REPS, base_ms);
    std::vector<tune_logic::Cand> tl; std::vector<size_t> map_back;
    for (size_t ci = 0; ci < cands.size(); ++ci) {
        const ExtCand &c = cands[ci];
        if (!c.ok || !c.timed) continue;
        std::printf("lt dtype=%s T=%d N=%d K=%d ldy=%d heuristic_index=%d solution_id=%d solution=%s kernel=%s algo_config_hex=%s required_workspace_bytes=%zu algo_max_workspace_bytes=%zu finite=%s relative_l2=%.12g max_abs=%.12g padding_writes=%zu mean_ms=%.4f measure=%s\n",
                    dt, s.t, s.n, s.k, s.ldy, c.h, c.id, c.sol.c_str(), c.kernel.c_str(), c.config.c_str(), c.req, c.algo.max_workspace_bytes,
                    c.err.finite ? "true" : "false", c.err.rel_l2, c.err.max_abs, c.err.padding_writes, c.ms, o.amd ? "amd" : "legacy");
        emit_candidate(s, ws, c.h, c.id, c.req, c.algo.max_workspace_bytes, (float)c.ms, c.err, arch, version, c.sol, c.kernel, c.config);
        tune_logic::Cand t; t.heuristic_index = c.h; t.solution_id = c.id; t.workspace = c.req; t.ms = c.ms;
        tl.push_back(t); map_back.push_back(ci);
    }
    ++st.cases;
    if (tl.empty()) {
        std::printf("lt_unsupported dtype=%s T=%d N=%d K=%d ldy=%d status=no_valid_heuristics heuristic_count=%d\n", dt, s.t, s.n, s.k, s.ldy, heur_ok);
    } else {
        const auto f = st.prev.find({dt, s.n, s.k, s.ldy, s.t});
        const int inc_id = f == st.prev.end() ? -1 : f->second;
        const tune_logic::Pick pk = tune_logic::pick_row(tl, o.engine_ws, inc_id, o.min_margin_pct);
        // census: does the time winner come from the heuristic's first 16?
        const auto &win = tl[(size_t)pk.overall];
        const bool top16 = tune_logic::in_heuristic_top(win);
        if (!top16) ++st.non_top16;
        int h0rank = -1;
        for (size_t i = 0; i < tl.size(); ++i) if (tl[i].heuristic_index == 0) h0rank = tune_logic::rank_by_time(tl, i);
        const int written_rank = pk.best >= 0 ? tune_logic::rank_by_time(tl, (size_t)pk.best) : -1;
        std::printf("%s\n", tune_logic::rank_json(dt, s.t, s.n, s.k, s.ldy, win.heuristic_index, top16, written_rank, h0rank, (int)tl.size()).c_str());
        if (pk.needs_more_workspace) {
            ++st.needs_more_ws;
            const auto &bw = pk.best >= 0 ? tl[(size_t)pk.best] : win;
            std::printf("lt_needs_more_workspace dtype=%s T=%d N=%d K=%d ldy=%d solution_id=%d required_workspace_bytes=%zu engine_workspace_bytes=%zu mean_ms=%.4f best_within_engine_solution_id=%d best_within_engine_mean_ms=%.4f\n",
                        dt, s.t, s.n, s.k, s.ldy, win.solution_id, win.workspace, o.engine_ws, win.ms, bw.solution_id, bw.ms);
        }
        if (inc_id >= 0)
            std::printf("lt_margin dtype=%s T=%d N=%d K=%d ldy=%d incumbent_id=%d incumbent_missing=%d winner_id=%d winner_mean_ms=%.4f min_margin_pct=%.3f kept_incumbent=%d\n",
                        dt, s.t, s.n, s.k, s.ldy, inc_id, pk.incumbent_missing ? 1 : 0, tl[(size_t)(pk.kept_incumbent ? pk.overall : pk.best)].solution_id,
                        tl[(size_t)(pk.kept_incumbent ? pk.overall : pk.best)].ms, o.min_margin_pct, pk.kept_incumbent ? 1 : 0);
        if (pk.kept_incumbent) { ++st.kept_incumbent; std::printf("kept_incumbent dtype=%s T=%d N=%d K=%d ldy=%d solution_id=%d\n", dt, s.t, s.n, s.k, s.ldy, inc_id); }
        if (pk.best < 0) {
            std::printf("lt_unsupported dtype=%s T=%d N=%d K=%d ldy=%d status=no_row_within_engine_workspace engine_workspace_bytes=%zu\n", dt, s.t, s.n, s.k, s.ldy, o.engine_ws);
        } else {
            const ExtCand &c = cands[map_back[(size_t)pk.best]];
            Best b{s, c.h, c.id, c.req, c.algo.max_workspace_bytes, (float)c.ms, c.err, c.sol, c.kernel, c.config};
            if (g_hash_fields) {   // T2 (--format v3) in the extended path: name hashes of the row and up to two ranked alternates
                b.sol_hash = strata::prefill::hipblaslt::fnv1a64(c.sol); b.kern_hash = strata::prefill::hipblaslt::fnv1a64(c.kernel);
                std::vector<strata::prefill::hipblaslt::AltCandidate> ac;   // every timed, accuracy-passing candidate
                for (size_t i = 0; i < tl.size(); ++i) {
                    const ExtCand &x = cands[map_back[i]];
                    ac.push_back({(float)x.ms, x.req, strata::prefill::hipblaslt::fnv1a64(x.sol)});
                }
                // the row's own workspace must fit the ENGINE workspace (o.engine_ws), so alternates are capped by it too
                strata::prefill::hipblaslt::rank_alternates(b.sol_hash, (float)c.ms, ac, o.alt_pct, o.engine_ws, b.alt);
            }
            bests.push_back(b);
            std::printf("lt_best dtype=%s T=%d N=%d K=%d ldy=%d heuristic_index=%d solution_id=%d solution=%s kernel=%s algo_config_hex=%s required_workspace_bytes=%zu algo_max_workspace_bytes=%zu mean_ms=%.4f speedup_vs_blas=%.4fx finite=%s relative_l2=%.9g max_abs=%.9g padding_writes=%zu\n",
                        dt, s.t, s.n, s.k, s.ldy, c.h, c.id, c.sol.c_str(), c.kernel.c_str(), c.config.c_str(), c.req, c.algo.max_workspace_bytes, c.ms, base_ms / c.ms,
                        c.err.finite ? "true" : "false", c.err.rel_l2, c.err.max_abs, c.err.padding_writes);
            emit_best(b, ws, arch, version, hipver);
        }
    }
    std::fflush(stdout);
    (void)hipblasLtMatmulPreferenceDestroy(pref);
    (void)hipblasLtMatrixLayoutDestroy(cd); (void)hipblasLtMatrixLayoutDestroy(bd); (void)hipblasLtMatrixLayoutDestroy(ad);
    (void)hipblasLtMatmulDescDestroy(op);
    st.t_total += now_s() - t_case0;
}

} // namespace

int main(int argc,char **argv){
    Options o=options(argc,argv);
    hipblasHandle_t blas=nullptr;hipblasLtHandle_t lt=nullptr;
    BLAS_CHECK(hipblasCreate(&blas));LT_CHECK(hipblasLtCreate(&lt));
    int device=0,hipver=0,version=0;hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDevice(&device));HIP_CHECK(hipGetDeviceProperties(&prop,device));HIP_CHECK(hipRuntimeGetVersion(&hipver));
    const hipblasStatus_t vs=hipblasLtGetVersion(lt,&version);
    if(vs!=HIPBLAS_STATUS_SUCCESS){std::fprintf(stderr,"hipblasLtGetVersion failed: %d\n",(int)vs);return 2;}
    const std::string arch=arch_name(prop.gcnArchName);
    std::printf("meta device_arch=%s hipblaslt_version=%d hipblaslt_header_version=%d.%d.%d hip_runtime_version=%d\n",
      arch.c_str(),version,HIPBLASLT_VERSION_MAJOR,HIPBLASLT_VERSION_MINOR,HIPBLASLT_VERSION_PATCH,hipver);
    hipStream_t stream=nullptr;HIP_CHECK(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
    std::vector<Best>bests;
    g_hash_fields=(o.format=="v3");   // T2: --format v3 appends the hash fields (and, in best_json, alt_hashes) to the JSON lines, in both paths
    uint64_t cat_bf16=0,cat_f16=0;
    if(o.format=="v3"){
        size_t nb=0,nf=0;
        cat_bf16=catalog_fingerprint(lt,true,&nb);cat_f16=catalog_fingerprint(lt,false,&nf);
        std::printf("catalog dtype=bf16 algos=%zu fingerprint=%s\ncatalog dtype=f16 algos=%zu fingerprint=%s\n",
          nb,strata::prefill::hipblaslt::hash16(cat_bf16).c_str(),nf,strata::prefill::hipblaslt::hash16(cat_f16).c_str());
    }
    if(o.extended){
        // T4 extended path (opt-in). --format v1|v2|v3 (T2) works here too: rows carry the hashes and ranked alternates of the chosen candidates.
        ExtState st;
        if(!o.prev_table.empty()){
            std::ifstream f(o.prev_table);
            if(!f){std::fprintf(stderr,"cannot open --prev-table: %s\n",o.prev_table.c_str());return 2;}
            st.prev=tune_logic::parse_table(std::string((std::istreambuf_iterator<char>(f)),{}));
            std::printf("prev_table file=%s rows=%zu\n",o.prev_table.c_str(),st.prev.size());
        }
        std::printf("ext measure=%s all_algos=%d workspace_mib=%zu engine_ws_mib=%zu warm_ms=%d rot_mib=%d iters=%d reps=%d halve_keep=%d seed=%llu min_margin_pct=%.3f\n",
          o.amd?"amd":"legacy",o.all_algos?1:0,o.workspace>>20,o.engine_ws>>20,o.warm_ms,o.rot_mib,o.iters,o.reps,o.halve_keep,(unsigned long long)o.seed,o.min_margin_pct);
        const double t0=now_s();
        for(size_t i=0;i<o.shapes.size();++i)run_case_ex(blas,lt,o.shapes[i],(int)i,o,stream,arch,version,hipver,bests,st);
        const double wall=now_s()-t0;
        std::printf("summary non_top16_wins=%d of %d cases kept_incumbent=%d needs_more_workspace=%d\n",st.non_top16,st.cases,st.kept_incumbent,st.needs_more_ws);
        std::printf("phase_times warm_s=%.1f check_s=%.1f candidates_s=%.1f wall_s=%.1f\n",st.t_warm,st.t_check,st.t_cand,wall);
    } else
    for(size_t i=0;i<o.shapes.size();++i)run_case(blas,lt,o.shapes[i],(int)i,o.workspace,stream,arch,version,hipver,bests,o.alt_pct);
    tuning_file(o.tuning_out,arch,version,bests,o.format,cat_bf16,cat_f16);
    HIP_CHECK(hipStreamSynchronize(stream));HIP_CHECK(hipStreamDestroy(stream));
    LT_CHECK(hipblasLtDestroy(lt));BLAS_CHECK(hipblasDestroy(blas));
    return 0;
}
