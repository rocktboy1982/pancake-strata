// src/kernels/cpu/iq3s_mr_box_bench.cpp - STRATA_CPU_IQ3S_MULTIROW microbenchmark on REAL IQ3_S blocks (code lead D).  A BOX program, built and run by
// iq3dev/cpu/d24cpu_bench.sh; it is not part of the CMake build.
//
// Reads the gate rows of one layer of the IQ3_S pack straight from the GGUF file (the stacked tensor ffn_gate_exps: expert e's 640 rows of 2560 values
// at off + e * 704000, 1100 bytes a row, type 21; the default is layer 17: off 19192385920 of the first file, from native_experts.txt), 64 experts
// (+1 for the stand-in up rows), then times the engine's AVX-2 multi-token rows (iq256_gu_rows: the OLD) against the decode-once kernel
// (iq3s_mr_gu_rows_v: the NEW) for N = 1..6 tokens at 1, 4 and 8 threads.  The up rows are the NEXT expert's gate bytes (real IQ3_S blocks, same
// size, no cache reuse between the two), so a call reads 2 x 704000 bytes per expert.  Each thread takes whole experts (a slice of the 64); the
// weights stream from DRAM when the 64 experts (about 90 MB with the up stand-in) exceed the caches: --experts / --mb raise it.
//
//     g++ -O3 -mavx2 -mfma -mf16c -std=c++17 -pthread -DSTRATA_AVXVNNI=0 -I engine/include -I engine/third_party/ggml \
//         engine/src/kernels/cpu/iq3s_mr_box_bench.cpp engine/src/kernels/cpu/iq_avx2.cpp engine/src/kernels/cpu/expert_layout.cpp -o iq3s_mr_box_bench
//     iq3s_mr_box_bench [--file F] [--off BYTES] [--stride 704000] [--experts 64] [--threads 1,4,8] [--nt 1,2,3,4,5,6] [--reps 9] [--synthetic]
//         --synthetic: random blocks instead of the file (no pack needed; also what a machine without the model runs)
// Output: one line per (threads, N, kernel): ms per pass over the experts (median of the rounds), GB/s of weights read, us per block-row, and the ratio
// to the OLD rows (median of per-round ratios, > 1 is faster).  A first block of lines checks that every NEW result is bit for bit the OLD one on the data.
// Rounds interleave the kernels so a noisy neighbour slows them together.
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace cpu = strata::kernels::cpu;
using Clock = std::chrono::steady_clock;

// the probes iq_avx2.cpp takes from expert_layout.cpp (declared in expert_layout.hpp), standalone
namespace strata::kernels::cpu {
bool cpu_avx2_ok() {
#if defined(__GNUC__)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return true;
#endif
}
bool cpu_avxvnni_ok() { return false; }
int iq256_gather_setting() {
    const char* v = std::getenv("STRATA_IQ256_GATHER");
    return v == nullptr ? 0 : (std::atoi(v) != 0 ? 1 : 0);
}
bool cpu_gather_fast() { return false; }
bool cpu_gather_fast_here() { return false; }
}  // namespace strata::kernels::cpu

namespace {

constexpr int kN = 2560, kRows = 640, kNb = kN / 256, kBlk = 110;
constexpr size_t kRowBytes = (size_t) kNb * kBlk;   // 1100
constexpr int kMaxNt = 6;

std::vector<int> parse_list(const char* s) {
    std::vector<int> v;
    while (*s) {
        v.push_back(std::atoi(s));
        while (*s && *s != ',') ++s;
        if (*s == ',') ++s;
    }
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    if (!cpu::cpu_avx2_ok()) {
        std::printf("iq3s_mr_box_bench: no AVX2\n");
        return 77;
    }
    std::string file = "/home/dan/clone-of-d/Strata-data/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf";
    uint64_t off = 19192385920ull, stride = 704000;
    int nexp = 64, reps = 9;
    bool synthetic = false;
    std::vector<int> threads = {1, 4, 8}, nts = {1, 2, 3, 4, 5, 6};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--file" && i + 1 < argc) file = argv[++i];
        else if (a == "--off" && i + 1 < argc) off = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--stride" && i + 1 < argc) stride = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--experts" && i + 1 < argc) nexp = std::atoi(argv[++i]);
        else if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = parse_list(argv[++i]);
        else if (a == "--nt" && i + 1 < argc) nts = parse_list(argv[++i]);
        else if (a == "--synthetic") synthetic = true;
    }
    // experts 0..nexp (nexp + 1 of them: expert e's up rows are expert e + 1's gate bytes)
    const size_t total = (size_t) (nexp + 1) * stride;
    std::vector<uint8_t> w(total);
    if (!synthetic) {
        FILE* f = std::fopen(file.c_str(), "rb");
        if (f == nullptr) {
            std::printf("iq3s_mr_box_bench: cannot open %s (use --synthetic)\n", file.c_str());
            return 2;
        }
#if defined(_WIN32)
        _fseeki64(f, (long long) off, SEEK_SET);
#else
        fseeko(f, (off_t) off, SEEK_SET);
#endif
        const size_t got = std::fread(w.data(), 1, total, f);
        std::fclose(f);
        if (got != total) {
            std::printf("iq3s_mr_box_bench: short read %zu of %zu bytes at offset %llu\n", got, total, (unsigned long long) off);
            return 2;
        }
        // the first block's f16 d of a real row is a small finite number: a cheap sanity check that the offset is a tensor of IQ3_S blocks
        uint16_t d0;
        std::memcpy(&d0, w.data(), 2);
        std::printf("real IQ3_S blocks: %zu bytes from %s at %llu, first block d (f16 bits) %04x\n", total, file.c_str(), (unsigned long long) off, d0);
    } else {
        std::mt19937 rng(5);
        for (auto& b : w) b = (uint8_t) rng();
        for (size_t o = 0; o + kBlk <= w.size(); o += kBlk) {   // keep the f16 scales finite
            const uint16_t d = (uint16_t) (0x2c00 | (rng() & 0x03ff));
            std::memcpy(&w[o], &d, 2);
        }
        std::printf("synthetic random IQ3_S blocks: %zu bytes\n", total);
    }
    // activations: kMaxNt random tokens in Q8_K, the way the engine quantizes them
    std::vector<std::vector<uint8_t>> act(kMaxNt, std::vector<uint8_t>((size_t) kNb * 292));
    {
        std::mt19937 rng(11);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x(kN);
        for (int t = 0; t < kMaxNt; ++t) {
            for (auto& v : x) v = nd(rng);
            cpu::q8k_quant_avx2(x.data(), act[(size_t) t].data(), kN);
        }
    }
    const void* ap[kMaxNt];
    for (int t = 0; t < kMaxNt; ++t) ap[t] = act[(size_t) t].data();
    const int variant = cpu::iq256_variant();
    std::printf("variant: gather %d vnni %d; %d experts x 2 x %llu bytes a pass; reps %d\n", (variant & cpu::kIq256Gather) ? 1 : 0, (variant & cpu::kIq256Vnni) ? 1 : 0, nexp,
                (unsigned long long) stride, reps);

    // ---- bit-for-bit check on this data (the stride must be a whole number of rows: 704000 = 640 x 1100)
    int bad = 0;
    for (int nt = 1; nt <= kMaxNt; ++nt) {
        std::vector<float> a((size_t) kMaxNt * kRows), b((size_t) kMaxNt * kRows), c((size_t) kMaxNt * kRows);
        float *pa[kMaxNt], *pb[kMaxNt], *pc[kMaxNt];
        for (int t = 0; t < kMaxNt; ++t) { pa[t] = &a[(size_t) t * kRows]; pb[t] = &b[(size_t) t * kRows]; pc[t] = &c[(size_t) t * kRows]; }
        for (int e = 0; e < std::min(nexp, 8); ++e) {
            const uint8_t* blob = w.data() + (size_t) e * stride;
            cpu::iq256_gu_rows_v(variant, 21, blob, kRowBytes, stride, kN, ap, nt, pa, 0, kRows);
            cpu::iq3s_mr_gu_rows_v(variant, -1, false, 21, blob, kRowBytes, stride, kN, ap, nt, pb, 0, kRows);
            cpu::iq3s_mr_gu_rows_v(variant, 0, false, 21, blob, kRowBytes, stride, kN, ap, nt, pc, 0, kRows);
            for (int t = 0; t < nt; ++t)
                if (std::memcmp(pa[t], pb[t], kRows * 4) != 0 || std::memcmp(pa[t], pc[t], kRows * 4) != 0) ++bad;
        }
        if (nt == 1) {
            float e1[kRows], m1[kRows];
            for (int e = 0; e < std::min(nexp, 8); ++e) {
                const uint8_t* blob = w.data() + (size_t) e * stride;
                float* pe[1] = {m1};
                cpu::iq256_gu_rows_exact_one(21, blob, kRowBytes, stride, kN, ap[0], e1, 0, kRows);
                cpu::iq3s_mr_gu_rows_v(variant, -1, true, 21, blob, kRowBytes, stride, kN, ap, 1, pe, 0, kRows);
                if (std::memcmp(e1, m1, sizeof e1) != 0) ++bad;
            }
        }
    }
    std::printf("bit-for-bit check on this data (NEW default + sign form vs OLD iq256_gu_rows at N=1..6, ggml order vs exact_one at N=1, 8 experts): %s\n",
                bad == 0 ? "IDENTICAL" : "DIFFERENT");
    if (bad != 0) return 1;

    // ---- timing
    std::printf("%-3s %-3s %-24s %10s %9s %13s %9s\n", "thr", "N", "kernel", "ms/pass", "GB/s", "us/block-row", "vs OLD");
    const double block_rows = (double) nexp * kRows * 2 * kNb;
    const double bytes = (double) nexp * 2 * stride;
    for (int T : threads) {
        for (int nt : nts) {
            if (nt < 1 || nt > kMaxNt) continue;
            struct K { const char* name; int kind; };   // kind 0 OLD, 1 NEW default, 2 NEW sign form, 3 NEW u8 form, 4 exact_one, 5 NEW ggml order
            std::vector<K> ks = {{"OLD iq256_gu_rows", 0}, {"NEW default rule", 1}, {"NEW sign form", 2}, {"NEW u8 form", 3}};
            if (nt == 1) { ks.push_back({"OLD exact_one (ggml)", 4}); ks.push_back({"NEW ggml order", 5}); }
            std::vector<std::vector<double>> tm(ks.size());
            for (int r = 0; r < reps; ++r) {
                for (size_t k = 0; k < ks.size(); ++k) {
                    std::atomic<int> next{0};
                    const auto t0 = Clock::now();
                    auto work = [&]() {
                        std::vector<float> ffb((size_t) kMaxNt * kRows);
                        float* ff[kMaxNt];
                        for (int t = 0; t < kMaxNt; ++t) ff[t] = &ffb[(size_t) t * kRows];
                        for (;;) {
                            const int e = next.fetch_add(1);
                            if (e >= nexp) break;
                            const uint8_t* blob = w.data() + (size_t) e * stride;
                            switch (ks[k].kind) {
                                case 0: cpu::iq256_gu_rows_v(variant, 21, blob, kRowBytes, stride, kN, ap, nt, ff, 0, kRows); break;
                                case 1: cpu::iq3s_mr_gu_rows_v(variant, -1, false, 21, blob, kRowBytes, stride, kN, ap, nt, ff, 0, kRows); break;
                                case 2: cpu::iq3s_mr_gu_rows_v(variant, 0, false, 21, blob, kRowBytes, stride, kN, ap, nt, ff, 0, kRows); break;
                                case 3: cpu::iq3s_mr_gu_rows_v(variant, 1, false, 21, blob, kRowBytes, stride, kN, ap, nt, ff, 0, kRows); break;
                                case 4: cpu::iq256_gu_rows_exact_one(21, blob, kRowBytes, stride, kN, ap[0], ff[0], 0, kRows); break;
                                default: cpu::iq3s_mr_gu_rows_v(variant, -1, true, 21, blob, kRowBytes, stride, kN, ap, 1, ff, 0, kRows); break;
                            }
                        }
                    };
                    std::vector<std::thread> th;
                    for (int i = 1; i < T; ++i) th.emplace_back(work);
                    work();
                    for (auto& x : th) x.join();
                    tm[k].push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
                }
            }
            for (size_t k = 0; k < ks.size(); ++k) {
                std::vector<double> v = tm[k], q;
                std::sort(v.begin(), v.end());
                const double med = v[v.size() / 2];
                for (int r = 0; r < reps; ++r) q.push_back(tm[0][(size_t) r] / tm[k][(size_t) r]);
                std::sort(q.begin(), q.end());
                std::printf("%-3d %-3d %-24s %10.3f %9.2f %13.5f %8.2fx\n", T, nt, ks[k].name, med, bytes / (med * 1e6), med * 1000.0 / block_rows * T, q[q.size() / 2]);
            }
        }
    }
    return 0;
}
