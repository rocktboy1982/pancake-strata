// tests/hip/pf_gemm_bench.cpp - the prompt's dense FP16 GEMM (pfg::kernel_bk64 and its default-off variants) timed per shape.
// A measurement tool, run by hand on the box (not a ctest).  TFLOPS = 2 * T * N * K / time (real T; the 128-row tiles of the last
// block row are computed anyway, so the kernel's own rate is up to 0.4% higher for T = 21667).
//
//   pf_gemm_bench [--shapes T:N:K,T:N:K,...] [--variants s.n.x.t,...] [--reps 30] [--warmup 5] [--check] [--sclk]
//     --shapes    default: the 65K prompt's launches, chunk 21667 (N 6144 / 10240 / 12288 at K 2560, N 2560 at K 6144 / 4096) and chunk 16000
//     --variants  sched.nts.xswz.tilesel quadruples (see strata_pf_gemm_f16_ld_variant); default 0.0.0.0 (the default launch), 3.0.0.0, 0.1.0.0,
//                 0.2.0.0, 0.0.1.0, 1.0.1.0, 1.1.1.0, 1.2.1.0, 0.0.0.1
//     --check     memcmp of every variant's Y against the default's, per shape (exit 1 on a difference)
//     --sclk      sample the shader clock while a variant runs: the '*' level of /sys/class/drm/card*/device/pp_dpm_sclk every 50 ms
//                 (a DPM level, not the SMU's current clock; for current_gfxclk run bench/results/2026-12-02-arch/gpu_clock_log.sh beside it)
// Beside it on the box (nothing else may use the GPU):  sh bench/results/2026-12-02-arch/gpu_clock_log.sh start /tmp/pfclk 0.2
//   ./pf_gemm_bench --check --sclk ; sh .../gpu_clock_log.sh stop /tmp/pfclk ; sh .../gpu_clock_log.sh summary /tmp/pfclk
#include <cuda_runtime.h>
#include <hip/hip_fp16.h>

#include "wmma_gemm.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#define HIP_CHECK(call) do { const hipError_t e_ = (call); if (e_ != hipSuccess) { std::fprintf(stderr, "HIP failure at %s:%d: %s: %s\n", __FILE__, __LINE__, #call, hipGetErrorString(e_)); std::exit(2); } } while (0)

namespace {
struct Shape { int64_t T, N, K; };
struct Var { int s, n, x, t; };

std::vector<std::string> split(const std::string& s, char c) {
    std::vector<std::string> out; std::string cur; std::istringstream is(s);
    while (std::getline(is, cur, c)) if (!cur.empty()) out.push_back(cur);
    return out;
}

// the '*' (active) level of the first card's pp_dpm_sclk, in MHz; 0 when unreadable
int read_sclk_mhz() {
    for (int card = 0; card < 8; ++card) {
        std::ifstream f("/sys/class/drm/card" + std::to_string(card) + "/device/pp_dpm_sclk");
        std::string line;
        while (f && std::getline(f, line))
            if (line.find('*') != std::string::npos) { const size_t c = line.find(':'); return c == std::string::npos ? 0 : std::atoi(line.c_str() + c + 1); }
    }
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    std::vector<Shape> shapes = {{21667, 6144, 2560}, {21667, 10240, 2560}, {21667, 12288, 2560}, {21667, 2560, 6144}, {21667, 2560, 4096},
                                 {16000, 6144, 2560}, {16000, 10240, 2560}, {16000, 12288, 2560}, {16000, 2560, 6144}};
    std::vector<Var> vars = {{0, 0, 0, 0}, {3, 0, 0, 0}, {0, 1, 0, 0}, {0, 2, 0, 0}, {0, 0, 1, 0}, {1, 0, 1, 0}, {1, 1, 1, 0}, {1, 2, 1, 0}, {0, 0, 0, 1}};
    int reps = 30, warmup = 5;
    bool check = false, sclk = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--shapes") { shapes.clear(); for (auto& t : split(val(), ',')) { auto p = split(t, ':'); if (p.size() != 3) { std::fprintf(stderr, "bad shape %s\n", t.c_str()); return 2; } shapes.push_back({atoll(p[0].c_str()), atoll(p[1].c_str()), atoll(p[2].c_str())}); } }
        else if (a == "--variants") { vars.clear(); for (auto& t : split(val(), ',')) { auto p = split(t, '.'); if (p.size() != 4) { std::fprintf(stderr, "bad variant %s\n", t.c_str()); return 2; } vars.push_back({atoi(p[0].c_str()), atoi(p[1].c_str()), atoi(p[2].c_str()), atoi(p[3].c_str())}); } }
        else if (a == "--reps") reps = atoi(val().c_str());
        else if (a == "--warmup") warmup = atoi(val().c_str());
        else if (a == "--check") check = true;
        else if (a == "--sclk") sclk = true;
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("device %s (%s), %d CUs\n", prop.name, prop.gcnArchName, prop.multiProcessorCount);
    hipStream_t stream; HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    hipEvent_t e0, e1; HIP_CHECK(hipEventCreate(&e0)); HIP_CHECK(hipEventCreate(&e1));
    std::mt19937 rng(7); std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    int failures = 0;
    std::printf("%-22s %-7s %-6s %-6s %-9s %-9s %-8s %s\n", "shape T:N:K", "variant", "blocks", "ms", "TFLOPS", "vs.0.0.0.0", "sclk MHz", "check");
    for (const Shape& sh : shapes) {
        const int64_t ldx = sh.K + 64, ldw = sh.K, ldy = sh.N;   // padded X (STRATA_PF_PAD), as the engine launches
        const size_t xc = (size_t) sh.T * ldx, wc = (size_t) sh.N * ldw, yc = (size_t) sh.T * ldy;
        std::vector<uint16_t> hx(xc, 0), hw(wc);
        for (size_t i = 0; i < xc; ++i) hx[i] = static_cast<__half_raw>(__float2half_rn(dist(rng))).x;
        for (size_t i = 0; i < wc; ++i) hw[i] = static_cast<__half_raw>(__float2half_rn(dist(rng) * 0.05f)).x;
        void *dx, *dw, *dy;
        HIP_CHECK(hipMalloc(&dx, xc * 2)); HIP_CHECK(hipMalloc(&dw, wc * 2)); HIP_CHECK(hipMalloc(&dy, yc * 4));
        HIP_CHECK(hipMemcpy(dx, hx.data(), xc * 2, hipMemcpyHostToDevice)); HIP_CHECK(hipMemcpy(dw, hw.data(), wc * 2, hipMemcpyHostToDevice));
        std::vector<float> ref;
        double base_ms = 0.0;
        for (const Var& v : vars) {
            auto launch = [&]() { return strata_pf_gemm_f16_ld_variant((const uint16_t*) dx, ldx, (const uint16_t*) dw, ldw, (float*) dy, sh.T, sh.N, sh.K, ldy, 0.0f, stream, v.s, v.n, v.x, v.t); };
            char name[32]; std::snprintf(name, sizeof name, "%d.%d.%d.%d", v.s, v.n, v.x, v.t);
            if (!launch()) { std::printf("%-22s %-7s declined\n", (std::to_string(sh.T) + ":" + std::to_string(sh.N) + ":" + std::to_string(sh.K)).c_str(), name); continue; }
            HIP_CHECK(hipStreamSynchronize(stream));
            for (int i = 0; i < warmup; ++i) launch();
            HIP_CHECK(hipStreamSynchronize(stream));
            std::atomic<bool> stop{false}; std::vector<int> clk;
            std::thread th;
            if (sclk) th = std::thread([&] { while (!stop.load()) { const int c = read_sclk_mhz(); if (c) clk.push_back(c); std::this_thread::sleep_for(std::chrono::milliseconds(50)); } });
            std::vector<float> times;
            for (int i = 0; i < reps; ++i) {
                HIP_CHECK(hipEventRecord(e0, stream)); launch(); HIP_CHECK(hipEventRecord(e1, stream)); HIP_CHECK(hipEventSynchronize(e1));
                float ms = 0; HIP_CHECK(hipEventElapsedTime(&ms, e0, e1)); times.push_back(ms);
            }
            stop = true; if (th.joinable()) th.join();
            std::sort(times.begin(), times.end());
            const double ms = times[times.size() / 2];   // median
            if (&v == &vars[0]) base_ms = ms;
            const int64_t blocks = ((sh.T + 127) / 128) * ((sh.N + 255) / 256);
            std::string chk = "-";
            if (check) {
                std::vector<float> got(yc);
                HIP_CHECK(hipMemcpy(got.data(), dy, yc * 4, hipMemcpyDeviceToHost));
                if (&v == &vars[0]) { ref = got; chk = "ref"; }
                else if (ref.empty()) chk = "no ref";
                else if (std::memcmp(got.data(), ref.data(), yc * 4) == 0) chk = "identical";
                else { chk = "DIFFERS"; ++failures; }
            }
            char clkbuf[40] = "-";
            if (!clk.empty()) { std::sort(clk.begin(), clk.end()); std::snprintf(clkbuf, sizeof clkbuf, "%d-%d", clk.front(), clk.back()); }
            std::printf("%-22s %-7s %-6lld %-6.3f %-9.2f %-9.3f %-8s %s\n", (std::to_string(sh.T) + ":" + std::to_string(sh.N) + ":" + std::to_string(sh.K)).c_str(), name,
                        (long long) blocks, ms, 2.0 * sh.T * sh.N * sh.K / (ms * 1e-3) / 1e12, base_ms > 0 ? base_ms / ms : 1.0, clkbuf, chk.c_str());
        }
        HIP_CHECK(hipFree(dx)); HIP_CHECK(hipFree(dw)); HIP_CHECK(hipFree(dy));
    }
    if (check && failures) { std::fprintf(stderr, "pf_gemm_bench: %d variant(s) differ from the default\n", failures); return 1; }
    return 0;
}
