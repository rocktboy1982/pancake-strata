// STRATA_POOL_STATIC_ROWS (ExpertPool::set_static_rows) against the pool's default schedule: the outputs of a native layer call must be the same bits.
// The rows of every expert are independent of each other, so a fixed per-thread row partition (and a different thread that quantizes the intermediate) cannot
// change a value; this test checks it for two expert formats - Q4_0 / Q4_0 (the dependency path of the default pool) and IQ2_XS gate/up with a Q2_0 down (the
// two-phase path, the daily model's) - at 1 to 97 experts of 1 to 8 tokens, every mode, with and without the host thread, with forced L3 groups, and with the
// workers sleeping between batches.  No model, no GPU; random weights with finite scales.
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace cpu = strata::kernels::cpu;

static void put_env(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

static bool run_case(int gu_type, int d_type, const char* name) {
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(gu_type, d_type, cpu::H, cpu::FF, f, err)) {
        std::printf("pool_static_rows_test: %s: %s - skipped\n", name, err.c_str());
        return true;
    }
    std::mt19937 rng(12345 + (unsigned) gu_type);
    const int kBlobs = 5;
    std::vector<std::vector<uint8_t>> blob((size_t) kBlobs, std::vector<uint8_t>(f.bytes));
    for (auto& b : blob) {
        for (auto& x : b) x = (uint8_t) rng();
        // every block's fp16 scale (the first two bytes of a block of these formats) a small finite number, so the sums stay finite
        auto fix = [&](size_t off, size_t row, int rows, size_t block_bytes) {
            for (int r = 0; r < rows; ++r)
                for (size_t o = 0; o + block_bytes <= row; o += block_bytes) {
                    b[off + (size_t) r * row + o] = 0x66;
                    b[off + (size_t) r * row + o + 1] = 0x2e;
                }
        };
        auto block_bytes = [](int type) -> size_t { return type == 17 ? 74 : 18; };   // IQ2_XS 74 per 256 values; Q4_0 and Q2_0 18 per 32 / 64
        fix(0, f.gu_row, cpu::FF, block_bytes(gu_type));
        fix(f.up_off, f.gu_row, cpu::FF, block_bytes(gu_type));
        fix(f.down_off, f.d_row, cpu::H, block_bytes(d_type));
    }
    std::vector<std::vector<uint8_t>> act(cpu::MAXT, std::vector<uint8_t>(cpu::kNativeActBytes));
    std::vector<cpu::ActQ> qact(cpu::MAXT);
    std::vector<float> x(cpu::H);
    for (int t = 0; t < cpu::MAXT; ++t) {
        for (int i = 0; i < cpu::H; ++i) x[i] = std::sin((float) (i + 13 * t) * 0.031f);
        cpu::native_quant_act(f, x.data(), act[t].data());
        cpu::act_quant_any(x.data(), cpu::H, qact[t]);
    }
    int checks = 0;
    for (int n : {1, 3, 8, cpu::ExpertPool::kMaxSplitMulti + 1}) {
        std::vector<cpu::ExpertJobMulti> jobs((size_t) n);
        std::vector<float> out((size_t) n * cpu::MAXT * cpu::H);
        for (int e = 0; e < n; ++e) {
            jobs[(size_t) e].blob = blob[(size_t) (e % kBlobs)].data();
            jobs[(size_t) e].nt = e % 3 == 0 ? 1 : e % 3 == 1 ? 4 : cpu::MAXT;
            for (int t = 0; t < jobs[(size_t) e].nt; ++t) {
                jobs[(size_t) e].nact[t] = act[(size_t) t].data();
                jobs[(size_t) e].act[t] = &qact[(size_t) t];
                jobs[(size_t) e].out[t] = out.data() + ((size_t) e * cpu::MAXT + (size_t) t) * cpu::H;
            }
        }
        auto nan_out = [&] {
            for (const auto& job : jobs)
                for (int t = 0; t < job.nt; ++t) std::fill(job.out[t], job.out[t] + cpu::H, std::numeric_limits<float>::quiet_NaN());
        };
        nan_out();
        {   // the default schedule is the reference
            cpu::ExpertPool baseline(3, false);
            baseline.run_split_multi_native(f, jobs.data(), n);
        }
        const std::vector<float> ref = out;
        size_t nan_count = 0;
        for (const auto& job : jobs)
            for (int t = 0; t < job.nt; ++t)
                for (int i = 0; i < cpu::H; ++i) if (std::isnan(job.out[t][i])) ++nan_count;
        if (nan_count != 0) {
            std::fprintf(stderr, "%s n=%d: the reference left %zu NaN outputs\n", name, n, nan_count);
            return false;
        }
        const bool big = n > cpu::ExpertPool::kMaxSplitMulti;   // the chunked call: a few combinations only (each run reads 97 experts)
        for (int sleepy = 0; sleepy < (big ? 1 : 2); ++sleepy) {
            put_env("STRATA_POOL_SPIN_US", sleepy ? "0" : "20000");
            for (int mode : {1, 2, 3})
                for (int groups : {0, 2, 3})
                    for (bool host : {false, true})
                        for (int workers : {2, 3, 5}) {
                            if (mode < 3 && groups != 0) continue;
                            if (big && (workers != 3 || groups == 3 || mode == 2)) continue;
                            cpu::ExpertPool pool(workers, false, host);
                            if (!pool.set_static_rows(mode, groups) || pool.static_rows() != mode) {
                                std::fprintf(stderr, "%s: set_static_rows(%d, %d) refused (workers=%d host=%d)\n", name, mode, groups, workers, host);
                                return false;
                            }
                            for (int repeat = 0; repeat < (big ? 1 : 2); ++repeat) {
                                nan_out();
                                pool.run_split_multi_native(f, jobs.data(), n);
                                if (std::memcmp(ref.data(), out.data(), out.size() * sizeof(float)) != 0) {
                                    std::fprintf(stderr, "%s MISMATCH n=%d mode=%d groups=%d workers=%d host=%d sleepy=%d repeat=%d (%s)\n", name, n, mode, groups,
                                                 workers, host, sleepy, repeat, pool.static_rows_line().c_str());
                                    return false;
                                }
                                ++checks;
                            }
                        }
        }
    }
    {   // the pool turns the switch off again, and a one-worker pool refuses it
        cpu::ExpertPool one(1, false, false);
        if (one.set_static_rows(1)) { std::fprintf(stderr, "%s: a one-thread pool accepted STATIC_ROWS\n", name); return false; }
        cpu::ExpertPool two(3, false, true);
        if (!two.set_static_rows(2)) return false;
        std::printf("pool_static_rows_test: %s: %s\n", name, two.static_rows_line().c_str());
        two.set_static_rows(0);
        if (two.static_rows() != 0) return false;
    }
    std::printf("pool_static_rows_test: %s: %d runs bitwise equal to the default schedule\n", name, checks);
    return true;
}

int main() {
    if (!cpu::cpu_avx2_ok() && !cpu::cpu_avx1_ok()) { std::printf("pool_static_rows_test: no AVX on this CPU, skipped\n"); return 0; }
    if (!run_case(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, "q4_0/q4_0")) return 1;
    if (cpu::cpu_avx2_ok() && !run_case(17, 42, "iq2_xs/q2_0")) return 1;   // the daily pack's layers
    std::printf("pool_static_rows_test: ok\n");
    return 0;
}
