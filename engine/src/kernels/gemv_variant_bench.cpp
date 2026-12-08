// src/kernels/gemv_variant_bench.cpp - LEADS.md Part X X22 (tka3220 5fe026bf88, the MI100-tuned GEMV family), first step: what the dense IQ3_S / IQ2_XS decode GEMVs cost
// on THIS card, per shape and per kernel variant, and how close they run to the card's DRAM bandwidth, BEFORE any of the fork's kernels is ported.
//
//     build/gemv_variant_bench [reps = 500] [device = -1 (all)] [cases = all | a comma list of case numbers]
//
// The decode's dense projections at the model's own shapes (qwen3.8-flash-next: GDN qkv / out, QSA q, the shared expert), IQ3_S (21) and IQ2_XS (17), called with
// ncols = 1, 2, 4 and 8 (a verify window of that many rows).  Per call: events around each launch, every launch queued back to back, the median of `reps` after a
// warm-up, the weights rotating over copies that exceed the L2 so each call reads them cold from DRAM as the decode does each layer.  Synthetic bytes with sane
// block scales: the time does not depend on the values.  GB/s = weight bytes / time; pct = of the peak DRAM bandwidth (2 x memory clock x bus width / 8).
//
// Kernel variants that exist in this tree (all bitwise the same results, so every one is also a parity check against `default`):
//   default      native_mmvq as the engine runs it
//   rdna_wave3   native_mmvq_set_rdna_wave(3): one wave a row for the GEMVs the packed layouts leave (wave32 HIP builds; the same as default elsewhere)
//   old_iq       iq_set_old_kernels(true): the older IQ kernels that decode each weight part again per column
// The fork's own kernels (MMVX*, GX2, DOWN_L10 / L20 of X22) are NOT here: the lead says port them only if this table shows room.  A candidate plugs in without touching the
// engine: build with -DSTRATA_X22_CANDIDATE and link a file that defines
//     void x22_candidate_mmvq(int ggml_type, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);
// it then runs as the variant `candidate`, is compared bitwise with `default` (a DIFF is reported, not fatal for a lossy candidate: pass `lossy` as the 4th argument).
//
// One line per (case, ncols, variant):  case  cols  variant  us  GB/s  pct  parity-with-default  parity-with-single-column-calls.  Lines with '#' are context.
// Exit code 1 if a variant that must be bitwise differs from default, a column differs from its single-column call, an output is not finite, or CUDA fails.
// "room" lines at the end: per case the best variant's pct of peak; a case under 50 percent of peak at ncols 1 is where a better kernel could pay.  GPU time only.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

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

#if defined(STRATA_X22_CANDIDATE)
void x22_candidate_mmvq(int ggml_type, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);
#endif

namespace K = strata::kernels;

namespace {

struct Case {
    const char* name;
    int type;          // GGML type id: 21 = IQ3_S, 17 = IQ2_XS
    int n_in, n_out;
    int block_bytes;   // bytes per 256-value block (the fp16 scale d is the first two)
};

const Case CASES[] = {
    {"gdn qkv IQ3_S", 21, 2560, 10240, 110},
    {"gdn out IQ3_S", 21, 6144, 2560, 110},
    {"qsa q IQ3_S", 21, 2560, 12288, 110},
    {"shexp up IQ3_S", 21, 2560, 640, 110},
    {"gdn qkv IQ2_XS", 17, 2560, 10240, 74},
    {"gdn out IQ2_XS", 17, 6144, 2560, 74},
    {"shexp up IQ2_XS", 17, 2560, 640, 74},
    {"expert gate IQ2_XS", 17, 2560, 640, 74},
};
const int WIDTHS[] = {1, 2, 4, 8};

struct Variant {
    std::string name;
    bool bitwise;                       // must equal `default` bit for bit
    std::function<void()> enter, leave;
};

bool ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("CUDA: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}

struct Buf {
    std::vector<void*> w;
    size_t wbytes = 0;
    void* xq = nullptr;
    float* xf = nullptr;
    float* y = nullptr;
};

bool candidate_on = false;

void call(const Case& c, const Buf& b, int k, int ncols, float* y, cudaStream_t s) {
#if defined(STRATA_X22_CANDIDATE)
    if (candidate_on) { x22_candidate_mmvq(c.type, b.w[(size_t) k], b.xq, y, c.n_in, c.n_out, ncols, s); return; }
#endif
    K::native_mmvq(c.type, b.w[(size_t) k], b.xq, y, c.n_in, c.n_out, ncols, s);
}

void call_col(const Case& c, const Buf& b, int j, float* y, cudaStream_t s) {
    K::native_mmvq(c.type, b.w[0], (const uint8_t*) b.xq + K::native_q8_1_bytes(c.n_in, 1) * (size_t) j, y + (size_t) j * c.n_out, c.n_in, c.n_out, 1, s);
}

double median_us(const Case& c, const Buf& b, int ncols, int reps, cudaStream_t s, std::vector<cudaEvent_t>& ev) {
    const int nk = (int) b.w.size();
    for (int r = 0; r < 30; ++r) call(c, b, r % nk, ncols, b.y, s);
    for (int r = 0; r < reps; ++r) {
        cudaEventRecord(ev[(size_t) 2 * r], s);
        call(c, b, r % nk, ncols, b.y, s);
        cudaEventRecord(ev[(size_t) 2 * r + 1], s);
    }
    cudaStreamSynchronize(s);
    std::vector<float> t((size_t) reps);
    for (int r = 0; r < reps; ++r) cudaEventElapsedTime(&t[(size_t) r], ev[(size_t) 2 * r], ev[(size_t) 2 * r + 1]);
    std::nth_element(t.begin(), t.begin() + reps / 2, t.end());
    return 1000.0 * t[(size_t) reps / 2];
}

std::vector<bool> parse_cases(const char* arg, size_t n) {
    std::vector<bool> on(n, arg == nullptr || std::string(arg) == "all");
    if (!on.empty() && !on[0] && arg != nullptr) {
        std::string s(arg);
        size_t p = 0;
        while (p < s.size()) {
            const size_t q = s.find(',', p);
            const int i = std::atoi(s.substr(p, q == std::string::npos ? std::string::npos : q - p).c_str());
            if (i >= 0 && (size_t) i < n) on[(size_t) i] = true;
            if (q == std::string::npos) break;
            p = q + 1;
        }
    }
    return on;
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int reps = argc > 1 ? std::max(50, std::atoi(argv[1])) : 500;
    const int only = argc > 2 ? std::atoi(argv[2]) : -1;
    const std::vector<bool> case_on = parse_cases(argc > 3 ? argv[3] : nullptr, sizeof(CASES) / sizeof(CASES[0]));
    const bool lossy_candidate = argc > 4 && std::string(argv[4]) == "lossy";
    int n_dev = 0;
    if (!ck(cudaGetDeviceCount(&n_dev), "device count")) return 1;
    if (n_dev == 0) { std::printf("SKIP: no GPU\n"); return 77; }
    long long bad = 0;
    for (int dev = 0; dev < n_dev; ++dev) {
        if (only >= 0 && dev != only) continue;
        cudaSetDevice(dev);
        cudaDeviceProp pr{};
        cudaGetDeviceProperties(&pr, dev);
        int mclk_khz = 0, bus_bits = 0;
        cudaDeviceGetAttribute(&mclk_khz, cudaDevAttrMemoryClockRate, dev);
        cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev);
        const double peak = 2.0 * (double) mclk_khz * 1e3 * (double) bus_bits / 8.0;   // bytes / s
        std::printf("# device %d: %s, %d reps, median us per call; peak DRAM bandwidth %.1f GB/s (memory clock %d kHz, bus %d bit)\n", dev, pr.name, reps,
                    peak / 1e9, mclk_khz, bus_bits);
        std::vector<Variant> variants;
        variants.push_back({"default", true, [] {}, [] {}});
        variants.push_back({"rdna_wave3", true, [] { K::native_mmvq_set_rdna_wave(3); }, [] { K::native_mmvq_set_rdna_wave(0); }});
        variants.push_back({"old_iq", true, [] { K::iq_set_old_kernels(true); }, [] { K::iq_set_old_kernels(false); }});
#if defined(STRATA_X22_CANDIDATE)
        variants.push_back({"candidate", !lossy_candidate, [] { candidate_on = true; }, [] { candidate_on = false; }});
#else
        (void) lossy_candidate;
        std::printf("# no candidate kernel compiled (-DSTRATA_X22_CANDIDATE): the table below is the baseline of the in-tree variants only\n");
#endif
        cudaStream_t s;
        if (!ck(cudaStreamCreate(&s), "stream")) return 1;
        std::vector<cudaEvent_t> ev((size_t) 2 * reps);
        for (auto& e : ev) cudaEventCreate(&e);
        std::printf("%-20s %4s %-11s %9s %8s %6s  %s\n", "case", "cols", "variant", "us", "GB/s", "pct", "bitwise-vs-default  bitwise-vs-single-columns");
        std::vector<std::string> room;
        for (size_t ci = 0; ci < sizeof(CASES) / sizeof(CASES[0]); ++ci) {
            const Case& c = CASES[ci];
            if (!case_on[ci]) continue;
            if (!K::native_mmvq_supported(c.type)) { std::printf("%-20s unsupported type %d\n", c.name, c.type); continue; }
            std::mt19937 rng(91u + (unsigned) c.type * 131u + (unsigned) c.n_out);
            Buf b;
            b.wbytes = K::native_mmvq_weight_bytes(c.type, c.n_in, c.n_out);
            std::vector<uint8_t> w(b.wbytes);
            for (auto& x : w) x = (uint8_t) (rng() & 0xff);
            const size_t nb = (size_t) c.n_out * (size_t) (c.n_in / 256);
            for (size_t k = 0; k < nb; ++k) {
                const uint16_t h = sane_half(rng);
                std::memcpy(&w[k * (size_t) c.block_bytes], &h, 2);
            }
            const size_t copies = std::max<size_t>(1, std::min<size_t>(8, (96u << 20) / b.wbytes + 1));
            bool ok = true;
            for (size_t k = 0; k < copies && ok; ++k) {
                void* d = nullptr;
                ok = ck(cudaMalloc(&d, b.wbytes), "malloc w") && ck(cudaMemcpy(d, w.data(), b.wbytes, cudaMemcpyHostToDevice), "copy w");
                b.w.push_back(d);
            }
            std::vector<float> x((size_t) 8 * c.n_in);
            std::normal_distribution<float> nx(0.f, 1.f);
            for (auto& v : x) v = nx(rng);
            const size_t ybytes = (size_t) 8 * c.n_out * 4;
            ok = ok && ck(cudaMalloc((void**) &b.xf, x.size() * 4), "malloc x") && ck(cudaMemcpy(b.xf, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x") &&
                 ck(cudaMalloc((void**) &b.y, ybytes), "malloc y") && ck(cudaMalloc(&b.xq, K::native_q8_1_bytes(c.n_in, 8)), "malloc xq");
            float *yref = nullptr, *yv = nullptr, *y1 = nullptr;
            ok = ok && ck(cudaMalloc((void**) &yref, ybytes), "yref") && ck(cudaMalloc((void**) &yv, ybytes), "yv") && ck(cudaMalloc((void**) &y1, ybytes), "y1");
            if (!ok) return 1;
            K::quantize_q8_1_rows(b.xf, 8, c.n_in, b.xq, s);
            double best_pct1 = 0.0;
            std::string best_name1;
            for (int T : WIDTHS) {
                std::vector<uint32_t> href((size_t) T * c.n_out), hv(href.size()), h1(href.size());
                for (size_t vi = 0; vi < variants.size(); ++vi) {
                    Variant& v = variants[vi];
                    v.enter();
                    const double us = median_us(c, b, T, reps, s, ev);
                    float* dst = vi == 0 ? yref : yv;
                    call(c, b, 0, T, dst, s);
                    for (int j = 0; j < T; ++j) call_col(c, b, j, y1, s);
                    v.leave();
                    if (!ck(cudaStreamSynchronize(s), "run")) return 1;
                    cudaMemcpy(vi == 0 ? href.data() : hv.data(), dst, href.size() * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(h1.data(), y1, h1.size() * 4, cudaMemcpyDeviceToHost);
                    const std::vector<uint32_t>& out = vi == 0 ? href : hv;
                    const bool same_default = std::memcmp(out.data(), href.data(), out.size() * 4) == 0;
                    const bool same_cols = std::memcmp(out.data(), h1.data(), out.size() * 4) == 0;
                    long long nonfinite = 0;
                    for (uint32_t u : out) { float f; std::memcpy(&f, &u, 4); if (!std::isfinite(f)) ++nonfinite; }
                    if ((v.bitwise && !same_default) || nonfinite || (v.bitwise && !same_cols)) ++bad;
                    const double gbps = (double) b.wbytes / (us * 1e-6) / 1e9;
                    const double pct = peak > 0.0 ? 100.0 * gbps * 1e9 / peak : 0.0;
                    if (T == 1 && pct > best_pct1) { best_pct1 = pct; best_name1 = v.name; }
                    std::printf("%-20s %4d %-11s %9.2f %8.1f %6.1f  %s %s%s\n", c.name, T, v.name.c_str(), us, gbps, pct, same_default ? "ok" : (v.bitwise ? "DIFF" : "diff"),
                                same_cols ? "ok" : (v.bitwise ? "DIFF" : "diff"), nonfinite ? " NONFINITE" : "");
                }
            }
            char line[200];
            std::snprintf(line, sizeof(line), "room %-20s best at ncols 1: %-11s %5.1f%% of peak%s", c.name, best_name1.c_str(), best_pct1,
                          best_pct1 < 50.0 ? "  <- under 50 percent: a better kernel could pay here" : "");
            room.push_back(line);
            for (void* d : b.w) cudaFree(d);
            cudaFree(b.xq); cudaFree(b.xf); cudaFree(b.y); cudaFree(yref); cudaFree(yv); cudaFree(y1);
        }
        for (const std::string& r : room) std::printf("%s\n", r.c_str());
        for (auto& e : ev) cudaEventDestroy(e);
        cudaStreamDestroy(s);
    }
    std::printf("\ngemv_variant_bench: %s (%lld comparison(s) failed)\n", bad ? "FAILED" : "ok", bad);
    return bad ? 1 : 0;
}
