// src/kernels/cpu/iq_unroll_exact.cpp - the CMake option STRATA_CPU_UNROLL_HINTS (default OFF) puts `#pragma GCC unroll` on the
// accumulator-indexed loops of iq_avx2_rows.inl.  An unroll hint cannot change an operation or its order, so the bits must not
// move: this program prints one FNV-1a hash per (function, ggml type, variant, token count, row range) of the AVX-2 i-quant rows
// on seeded random blocks and activations.  Build the tree with the option OFF, run `iq_unroll_exact --write f.txt`; build it
// with the option ON, run `iq_unroll_exact --check f.txt` (exit 0 = every line equal).  With no argument it only prints.
//
//     iq_unroll_exact [--write FILE | --check FILE]
//
// Covered: iq256_rows, iq256_gu_rows (the main engine's rows) and iq256x_rows (EX: ggml's float order, A > 1 accumulators), every
// variant this CPU runs (plain AVX2, AVX-VNNI), 1..8 tokens, whole rows and a row range off the vector boundaries.  SKIP (77)
// without AVX2.
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"

#include "ggml.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace cpu = strata::kernels::cpu;

namespace {

constexpr int kMaxT = 8;
constexpr int kRows = 40;
constexpr size_t kQ8KBytes = 4 + 256 + 32;   // block_q8_K: d, qs[256], bsums[16]

uint64_t mix(uint64_t& s) {   // splitmix64
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

uint64_t fnv(const float* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const unsigned char* b = (const unsigned char*) p;
    for (size_t i = 0; i < n * sizeof(float); ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

// random bytes, then a sane fp16 scale at the front of every block (every format here starts its block with it)
void fill_blocks(uint8_t* p, size_t bytes, size_t block_bytes, uint64_t& seed) {
    for (size_t i = 0; i < bytes; i += 8) {
        const uint64_t v = mix(seed);
        std::memcpy(p + i, &v, std::min<size_t>(8, bytes - i));
    }
    for (size_t o = 0; o + block_bytes <= bytes; o += block_bytes) {
        const float d = (0.5f + (float) (mix(seed) >> 40) * (1.f / 16777216.f)) * 1e-3f;
        const ggml_fp16_t h = ggml_fp32_to_fp16(d);
        std::memcpy(p + o, &h, 2);
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string write_to, check_from;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--write" && i + 1 < argc) write_to = argv[++i];
        else if (std::string(argv[i]) == "--check" && i + 1 < argc) check_from = argv[++i];
        else { std::fprintf(stderr, "usage: iq_unroll_exact [--write FILE | --check FILE]\n"); return 2; }
    }
    if (!cpu::cpu_avx2_ok()) { std::printf("SKIP: no AVX2\n"); return 77; }
    std::vector<std::string> lines;
    const int types[] = {16, 17, 18, 21, 22, 23, 29};   // IQ2_XXS IQ2_XS IQ3_XXS IQ3_S IQ2_S IQ4_XS IQ1_M
    const int variants = cpu::iq256_variants();
    uint64_t seed = 0xC0FFEE1234ull;
    for (const int n : {2560, 512}) {
        // activations: kMaxT tokens, quantized as the engine does (q8k_quant_avx2)
        std::vector<uint8_t> act((size_t) kMaxT * (size_t) (n / 256) * kQ8KBytes);
        std::mt19937 rng(7u + (unsigned) n);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) n);
        const void* ap[kMaxT];
        for (int t = 0; t < kMaxT; ++t) {
            for (auto& v : x) v = nd(rng);
            uint8_t* y = act.data() + (size_t) t * (size_t) (n / 256) * kQ8KBytes;
            cpu::q8k_quant_avx2(x.data(), y, n);
            ap[t] = y;
        }
        for (const int type : types) {
            const bool main_ok = cpu::iq256_supported(type), ex_ok = cpu::iq256x_supported(type);
            if (!main_ok && !ex_ok) continue;
            const size_t rb = ggml_row_size((ggml_type) type, n);
            std::vector<uint8_t> blob(2 * (size_t) kRows * rb);
            fill_blocks(blob.data(), blob.size(), ggml_type_size((ggml_type) type), seed);
            const int ranges[2][2] = {{0, kRows}, {3, kRows - 2}};
            for (int nt = 1; nt <= kMaxT; ++nt)
                for (const auto& rg : ranges) {
                    const int r0 = rg[0], r1 = rg[1];
                    auto line = [&](const char* fn, int v, const float* o, size_t cnt) {
                        char b[160];
                        std::snprintf(b, sizeof b, "%s type=%d n=%d v=%d nt=%d rows=%d..%d %016llx", fn, type, n, v, nt, r0, r1,
                                      (unsigned long long) fnv(o, cnt));
                        lines.push_back(b);
                    };
                    std::vector<float> o((size_t) nt * kRows, 0.f);
                    float* op[kMaxT];
                    for (int s = 0; s <= variants; ++s) {
                        if ((s & ~variants) != 0) continue;
                        if (main_ok) {
                            for (int t = 0; t < nt; ++t) op[t] = o.data() + (size_t) t * kRows;
                            std::fill(o.begin(), o.end(), 0.f);
                            cpu::iq256_rows_v(s, type, blob.data(), rb, n, ap, nt, op, r0, r1);
                            line("rows", s, o.data(), o.size());
                            std::fill(o.begin(), o.end(), 0.f);
                            cpu::iq256_gu_rows_v(s, type, blob.data(), rb, (size_t) kRows * rb, n, ap, nt, op, r0, r1);
                            line("gu", s, o.data(), o.size());
                        }
                    }
                    if (ex_ok) {   // the DeepSeek lane's rows (no variant argument)
                        for (int t = 0; t < nt; ++t) op[t] = o.data() + (size_t) t * kRows;
                        std::fill(o.begin(), o.end(), 0.f);
                        cpu::iq256x_rows(type, blob.data(), rb, n, ap, nt, op, r0, r1);
                        line("rowsx", 0, o.data(), o.size());
                    }
                }
        }
    }
    for (const auto& l : lines) std::printf("%s\n", l.c_str());
    std::printf("%zu lines\n", lines.size());
    if (!write_to.empty()) {
        std::ofstream f(write_to);
        for (const auto& l : lines) f << l << "\n";
    }
    if (!check_from.empty()) {
        std::ifstream f(check_from);
        std::string s;
        size_t i = 0, bad = 0;
        while (std::getline(f, s)) {
            if (i >= lines.size() || lines[i] != s) { if (bad++ < 5) std::printf("DIFF line %zu: want '%s'\n", i, s.c_str()); }
            ++i;
        }
        if (i != lines.size()) { std::printf("DIFF: %zu lines in the file, %zu now\n", i, lines.size()); ++bad; }
        std::printf(bad == 0 ? "iq_unroll_exact: every line equal\n" : "iq_unroll_exact: %zu DIFFERENCES\n", bad);
        return bad == 0 ? 0 : 1;
    }
    return 0;
}
