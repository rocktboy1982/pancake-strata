// src/kernels/cpu/iq3s_q4_parity.cpp - STRATA_CPU_Q4REPACK (code lead I): the Q4-like IQ3_S gate/up rows against the rows the engine runs today, bit for bit,
// the hot-subset store and the engine's dispatch.  No GPU, no model: random blocks (every grid index, sign pattern and scale occurs) and activations quantized
// the way the engine quantizes them.
//
//     iq3s_q4_parity
//         1. rows: for n = 256 / 768 / 2560 and 1..4 tokens (5 and 6 are refused by the dispatch, checked in 3), row ranges of one row / an odd start / a tail:
//            iq3s_q4_gu_rows (multi-token order) == iq256_gu_rows_v's (memcmp); one token in ggml's order == iq256_gu_rows_exact_one's; a token of a group ==
//            the same token alone; an exhaustive block set (every grid index x all-negative / all-positive signs x +-127 activations: the pair sums at their
//            extremes); the repack itself: every element of a repacked block read back == ggml's dequantize_row_iq3_s value / scale.
//         2. store (the switch is set to a few slots when the environment has none): a repack appears after the second use, holds the bytes of iq3s_q4_repack_gu,
//            is refused for another source pointer, never exceeds the budget, is dropped by an invalidation, its slot is reused at the next note, and a hot
//            waiting expert trades with a cold repacked one.
//         3. dispatch: native_gu_rows_q4 == native_gu_rows (memcmp) wherever it takes the rows, and it declines 5-6 tokens and WindowInvariant.
//     iq3s_q4_parity --dispatch
//         the engine's native_gu_rows (or native_gu_rows_q4 when the switch is on) on an expert, 1..6 tokens: a hash of the outputs and the counters; run it with
//         STRATA_CPU_Q4REPACK unset and set and compare the hash (tools: iq3dev/q4).
//     iq3s_q4_parity --bench [--mb 256] [--reps 5] [--nt 1,2,4,6]
//         ms per expert on one thread, the engine's rows (iq256_gu_rows) against the Q4-like rows, interleaved rounds (a busy machine slows both).  INDICATIVE only.
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq3s_q4.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/native_expert.hpp"

#include "ggml.h"

#include <algorithm>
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

namespace {

int g_fail = 0;
long g_compared = 0;
#define CHECK(cond, ...)                                    \
    do {                                                    \
        if (!(cond)) {                                      \
            ++g_fail;                                       \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                       \
            std::printf("\n");                              \
        }                                                   \
    } while (0)

constexpr int kMaxNt = 8;
constexpr int kBlock = 110;

uint16_t rand_half(std::mt19937& rng) {
    const uint32_t e = 7 + rng() % 9;
    return (uint16_t) ((rng() & 1u) << 15 | e << 10 | (rng() & 0x3ffu));
}

void fill_rows(std::vector<uint8_t>& w, int rows, int nb, std::mt19937& rng) {
    w.assign((size_t) rows * nb * kBlock, 0);
    for (auto& b : w) b = (uint8_t) rng();
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < nb; ++i) {
            const uint16_t d = rand_half(rng);
            std::memcpy(&w[((size_t) r * nb + i) * kBlock], &d, 2);
        }
}

struct Acts {
    std::vector<std::vector<uint8_t>> buf;
    const void* ptr[kMaxNt];
};

void make_acts(Acts& a, int nt, int n, std::mt19937& rng, int mode) {
    a.buf.assign((size_t) nt, std::vector<uint8_t>((size_t) (n / 256) * 292));
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) n);
    for (int t = 0; t < nt; ++t) {
        for (int i = 0; i < n; ++i) {
            if (mode == 0) x[(size_t) i] = nd(rng) * (1.f + (float) (rng() % 4));
            else if (mode == 1) x[(size_t) i] = (rng() & 1) ? 1.f : -1.f;
            else x[(size_t) i] = ((i + t) & 1) ? 1.f : -1.f;
        }
        cpu::q8k_quant_avx2(x.data(), a.buf[(size_t) t].data(), n);
        a.ptr[t] = a.buf[(size_t) t].data();
    }
}

// every grid index (qs byte + qh bit), the largest scales
void fill_exhaustive(std::vector<uint8_t>& w, int& rows, int nb, std::mt19937& rng) {
    rows = std::max(2, (8 * 2 + nb - 1) / nb);
    fill_rows(w, rows, nb, rng);
    int idx = 0;
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < nb; ++i) {
            uint8_t* b = &w[((size_t) r * nb + i) * kBlock];
            for (int k = 0; k < 64; ++k) {
                const int g = (idx + k) % 512;
                b[2 + k] = (uint8_t) (g & 255);
                const int blk32 = k / 8, bit = k % 8;
                if (bit == 0) b[66 + blk32] = 0;
                b[66 + blk32] = (uint8_t) (b[66 + blk32] | ((g >> 8) & 1) << bit);
            }
            std::memset(b + 106, 0xff, 4);
            idx += 64;
        }
}

bool same_bits(const float* a, const float* b, size_t n) {
    ++g_compared;
    for (size_t i = 0; i < n; ++i)
        if (!std::isfinite(a[i]) || a[i] == -12345.f) { ++g_fail; std::printf("FAIL: non-finite or unwritten value %g at %zu\n", (double) a[i], i); break; }
    return std::memcmp(a, b, n * sizeof(float)) == 0;
}

struct Out {
    std::vector<float> v;
    float* ptr[kMaxNt];
    Out(int nt, int rows) : v((size_t) nt * rows, -12345.f) {
        for (int t = 0; t < nt; ++t) ptr[t] = v.data() + (size_t) t * rows;
    }
};

cpu::NativeFmt make_fmt(int n, int rows) {
    cpu::NativeFmt f;
    f.gu_type = 21;
    f.n_embd = n;
    f.n_ff = rows;
    f.gu_row = (size_t) (n / 256) * kBlock;
    f.up_off = (size_t) rows * f.gu_row;
    f.bytes = 2 * f.up_off;
    return f;
}

void test_geometry(int n, int rows, const std::vector<uint8_t>& w, const Acts& acts, const char* tag) {
    const cpu::NativeFmt f = make_fmt(n, rows);
    std::vector<uint8_t> q4(cpu::iq3s_q4_gu_bytes(f) + 64);
    cpu::iq3s_q4_repack_gu(f, w.data(), q4.data());
    const int variant = cpu::iq256_variant();
    const int ranges[][2] = {{0, rows}, {1, 2}, {rows - 1, rows}, {3, std::min(rows, 12)}, {rows / 2, rows}, {0, 1}};
    for (int nt = 1; nt <= cpu::kIq3sQ4MaxTokens; ++nt) {
        Out ref(nt, rows);
        cpu::iq256_gu_rows_v(variant, 21, w.data(), f.gu_row, f.up_off, n, acts.ptr, nt, ref.ptr, 0, rows);
        for (const auto& rg : ranges) {
            if (rg[1] <= rg[0]) continue;
            Out got(nt, rows);
            cpu::iq3s_q4_gu_rows(false, f, q4.data(), acts.ptr, nt, got.ptr, rg[0], rg[1]);
            for (int t = 0; t < nt; ++t) {
                CHECK(same_bits(got.ptr[t] + rg[0], ref.ptr[t] + rg[0], (size_t) (rg[1] - rg[0])), "%s n %d nt %d rows [%d,%d) token %d: differs from iq256_gu_rows", tag, n, nt, rg[0], rg[1], t);
                for (int r = 0; r < rows; ++r)
                    if (r < rg[0] || r >= rg[1]) CHECK(got.ptr[t][r] == -12345.f, "%s: wrote outside the range (row %d)", tag, r);
            }
        }
        if (nt > 1)
            for (int t = 0; t < nt; ++t) {
                Out alone(1, rows), grp(nt, rows);
                const void* one[1] = {acts.ptr[t]};
                cpu::iq3s_q4_gu_rows(false, f, q4.data(), one, 1, alone.ptr, 0, rows);
                cpu::iq3s_q4_gu_rows(false, f, q4.data(), acts.ptr, nt, grp.ptr, 0, rows);
                CHECK(same_bits(alone.ptr[0], grp.ptr[t], (size_t) rows), "%s n %d nt %d token %d: alone != in the group", tag, n, nt, t);
            }
    }
    Out ref(1, rows), got(1, rows);
    cpu::iq256_gu_rows_exact_one(21, w.data(), f.gu_row, f.up_off, n, acts.ptr[0], ref.ptr[0], 0, rows);
    cpu::iq3s_q4_gu_rows(true, f, q4.data(), acts.ptr, 1, got.ptr, 0, rows);
    CHECK(same_bits(got.ptr[0], ref.ptr[0], (size_t) rows), "%s n %d: ggml order differs from iq256_gu_rows_exact_one", tag, n);
}

// the repack against ggml's own dequantization: element k of a block == (d * (2s+1)) * (2c - 15), bit for bit
void test_repack_values(std::mt19937& rng) {
    const ggml_type_traits* tr = ggml_get_type_traits(GGML_TYPE_IQ3_S);
    CHECK(tr != nullptr && tr->to_float != nullptr, "ggml has no IQ3_S to_float");
    if (tr == nullptr || tr->to_float == nullptr) return;
    const int n = 512, rows = 8, nb = n / 256;
    std::vector<uint8_t> w;
    fill_rows(w, 2 * rows, nb, rng);
    const cpu::NativeFmt f = make_fmt(n, rows);
    std::vector<uint8_t> q4(cpu::iq3s_q4_gu_bytes(f));
    cpu::iq3s_q4_repack_gu(f, w.data(), q4.data());
    long bad = 0, tot = 0;
    for (int m = 0; m < 2; ++m)
        for (int r = 0; r < rows; ++r)
            for (int i = 0; i < nb; ++i) {
                const uint8_t* src = w.data() + (m ? f.up_off : 0) + (size_t) r * f.gu_row + (size_t) i * kBlock;
                const uint8_t* q = q4.data() + (size_t) m * rows * nb * cpu::kIq3sQ4Block + ((size_t) r * nb + (size_t) i) * cpu::kIq3sQ4Block;
                float ref[256];
                tr->to_float(src, ref, 256);
                uint16_t dh;
                std::memcpy(&dh, q + 128, 2);
                const float d = ggml_fp16_to_fp32((ggml_fp16_t) dh);
                for (int j = 0; j < 4; ++j)
                    for (int half = 0; half < 2; ++half) {
                        const int ib32 = 2 * j + half;
                        const int s = (q[130 + ib32 / 2] >> (4 * (ib32 & 1))) & 15;
                        const float db = d * (float) (1 + 2 * s);
                        for (int p = 0; p < 32; ++p) {
                            const int c = half ? q[32 * j + p] >> 4 : q[32 * j + p] & 15;
                            const float got = db * (float) (2 * c - 15);
                            ++tot;
                            if (std::memcmp(&got, &ref[32 * ib32 + p], 4) != 0) ++bad;
                        }
                    }
                CHECK(q[134] == 0 && q[135] == 0, "repack: pad bytes not zero");
            }
    CHECK(bad == 0, "repack: %ld of %ld elements differ from ggml's dequantize_row_iq3_s", bad, tot);
    std::printf("repack: %ld elements == ggml's dequantize_row_iq3_s, %ld differ\n", tot, bad);
}

bool wait_ready(int64_t want, int ms) {
    for (int t = 0; t < ms; t += 5) {
        if ((int64_t) cpu::iq3s_q4_counters().slots_ready >= want) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return (int64_t) cpu::iq3s_q4_counters().slots_ready >= want;
}

// the store, on its own small experts: n 512, 64 rows -> 2 * 64 * 2 * 136 = 34816 B a slot
void test_store(std::mt19937& rng) {
    if (!cpu::iq3s_q4_enabled()) {
        std::printf("store: STRATA_CPU_Q4REPACK is off or this CPU takes the AVX-512 rows: skipped\n");
        return;
    }
    const int n = 512, rows = 64, nb = n / 256;
    const cpu::NativeFmt f = make_fmt(n, rows);
    const size_t slot = cpu::iq3s_q4_gu_bytes(f);
    const int64_t slots = (int64_t) (cpu::iq3s_q4_budget_gib() * 1073741824.0 / (double) slot);
    std::printf("store: budget %g GiB = %lld slots of %zu B\n", cpu::iq3s_q4_budget_gib(), (long long) slots, slot);
    CHECK(slots >= 4 && slots <= 64, "the test wants 4..64 slots (set STRATA_CPU_Q4REPACK to about 0.0001-0.002); got %lld", (long long) slots);
    if (slots < 4 || slots > 64) return;
    const int kExperts = (int) slots + 10;
    std::vector<std::vector<uint8_t>> blob((size_t) kExperts);
    for (auto& b : blob) fill_rows(b, 2 * rows, nb, rng);
    const cpu::Iq3sQ4Counters c0 = cpu::iq3s_q4_counters();
    // 1. one note counts, the second asks for the repack
    for (int k = 0; k < kExperts; ++k) cpu::iq3s_q4_note((uint64_t) 100 + k, f, blob[(size_t) k].data());
    CHECK(cpu::iq3s_q4_lookup(100, blob[0].data()) == nullptr, "a repack after ONE use");
    for (int k = 0; k < kExperts; ++k) cpu::iq3s_q4_note((uint64_t) 100 + k, f, blob[(size_t) k].data());
    CHECK(wait_ready(slots, 10000), "only %llu of %lld slots became ready", (unsigned long long) cpu::iq3s_q4_counters().slots_ready, (long long) slots);
    // 2. what a slot holds, the wrong source, the budget
    int ready = 0;
    for (int k = 0; k < kExperts; ++k) {
        const uint8_t* got = cpu::iq3s_q4_lookup((uint64_t) 100 + k, blob[(size_t) k].data());
        if (got == nullptr) continue;
        ++ready;
        std::vector<uint8_t> want(slot);
        cpu::iq3s_q4_repack_gu(f, blob[(size_t) k].data(), want.data());
        CHECK(std::memcmp(got, want.data(), slot) == 0, "expert %d: the slot's bytes are not the repack", k);
        CHECK(cpu::iq3s_q4_lookup((uint64_t) 100 + k, blob[(size_t) (k + 1) % kExperts].data()) == nullptr, "expert %d: served for another source pointer", k);
    }
    CHECK(ready == slots, "%d experts ready, the budget is %lld slots", ready, (long long) slots);
    CHECK((int64_t) cpu::iq3s_q4_counters().slots_ready <= slots, "more ready slots than the budget");
    // 3. an invalidation drops it; the slot is reused at the next note
    int victim = -1, waiting = -1;
    for (int k = 0; k < kExperts; ++k) {
        const bool r = cpu::iq3s_q4_lookup((uint64_t) 100 + k, blob[(size_t) k].data()) != nullptr;
        if (r && victim < 0) victim = k;
        if (!r && waiting < 0) waiting = k;
    }
    CHECK(victim >= 0 && waiting >= 0, "no victim / no waiting expert");
    if (victim >= 0 && waiting >= 0) {
        cpu::iq3s_q4_invalidate((uint64_t) 100 + victim);
        CHECK(cpu::iq3s_q4_lookup((uint64_t) 100 + victim, blob[(size_t) victim].data()) == nullptr, "served after an invalidation");
        cpu::iq3s_q4_note((uint64_t) 100 + waiting, f, blob[(size_t) waiting].data());   // the safe point: the slot comes back, the waiting expert takes it
        CHECK(wait_ready(slots, 10000), "the freed slot was not reused");
        CHECK(cpu::iq3s_q4_lookup((uint64_t) 100 + waiting, blob[(size_t) waiting].data()) != nullptr, "the waiting expert has no repack after the swap");
        // the invalidated expert is noted at a NEW place (a moved blob): hits stay, nothing is served for the old pointer
        std::vector<uint8_t> moved = blob[(size_t) victim];
        cpu::iq3s_q4_note((uint64_t) 100 + victim, f, moved.data());
        CHECK(cpu::iq3s_q4_lookup((uint64_t) 100 + victim, blob[(size_t) victim].data()) == nullptr, "served for the old place after a move");
    }
    // 4. a hot waiting expert trades with a cold repacked one (refresh every 4096 notes)
    int hot = -1;
    for (int k = 0; k < kExperts; ++k)
        if (cpu::iq3s_q4_lookup((uint64_t) 100 + k, blob[(size_t) k].data()) == nullptr && k != victim) { hot = k; break; }
    if (hot >= 0) {
        for (int i = 0; i < 9000; ++i) cpu::iq3s_q4_note((uint64_t) 100 + hot, f, blob[(size_t) hot].data());
        for (int i = 0; i < 4; ++i) cpu::iq3s_q4_note((uint64_t) 100 + hot, f, blob[(size_t) hot].data());   // drains the quarantine, takes the freed slot
        wait_ready(slots, 10000);
        CHECK(cpu::iq3s_q4_lookup((uint64_t) 100 + hot, blob[(size_t) hot].data()) != nullptr, "the hot expert did not get a slot");
        CHECK(cpu::iq3s_q4_counters().evictions > c0.evictions, "no trade was counted");
    }
    char line[768];
    cpu::iq3s_q4_line(line, sizeof line, c0);
    std::printf("store: %s\n", line);
}

// the engine's dispatch (needs ggml: native_fmt, native_quant_act, native_gu_rows)
void test_dispatch(std::mt19937& rng) {
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(21, 20, 2560, 640, f, err)) {
        std::printf("dispatch: native_fmt refused: %s\n", err.c_str());
        ++g_fail;
        return;
    }
    std::vector<uint8_t> blob(f.bytes + 64);
    for (auto& b : blob) b = (uint8_t) rng();
    const int nb = 2560 / 256;
    for (int r = 0; r < 2 * 640; ++r)
        for (int i = 0; i < nb; ++i) {
            const uint16_t d = rand_half(rng);
            std::memcpy(&blob[(size_t) r * f.gu_row + (size_t) i * kBlock], &d, 2);
        }
    std::vector<uint8_t> q4(cpu::iq3s_q4_gu_bytes(f) + 64);
    cpu::iq3s_q4_repack_gu(f, blob.data(), q4.data());
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(2560);
    std::vector<std::vector<uint8_t>> act(6, std::vector<uint8_t>(f.act_bytes + 64));
    const void* ap[6];
    for (int t = 0; t < 6; ++t) {
        for (auto& v : x) v = nd(rng);
        cpu::native_quant_act(f, x.data(), act[(size_t) t].data());
        ap[t] = act[(size_t) t].data();
    }
    const bool on = cpu::iq3s_q4_enabled();
    int taken = 0;
    for (int nt = 1; nt <= 6; ++nt)
        for (const auto& rg : {std::pair<int, int>{0, 640}, std::pair<int, int>{5, 133}, std::pair<int, int>{639, 640}}) {
            Out ref(nt, 640), got(nt, 640);
            cpu::native_gu_rows(f, blob.data(), ap, nt, ref.ptr, rg.first, rg.second);
            const bool did = cpu::native_gu_rows_q4(f, q4.data(), ap, nt, got.ptr, rg.first, rg.second, cpu::NativeArithmetic::Default);
            CHECK(!(did && nt > cpu::kIq3sQ4MaxTokens), "nt %d taken (the limit is %d)", nt, cpu::kIq3sQ4MaxTokens);
            CHECK(!(did && !on), "taken with the switch off");
            if (nt >= 2 && nt <= cpu::kIq3sQ4MaxTokens && on && cpu::cpu_avx2_ok() && !cpu::cpu_avx512_ok()) CHECK(did, "nt %d declined where the rows are the engine's", nt);
            if (!did) continue;
            ++taken;
            for (int t = 0; t < nt; ++t)
                CHECK(same_bits(got.ptr[t] + rg.first, ref.ptr[t] + rg.first, (size_t) (rg.second - rg.first)), "dispatch nt %d token %d rows [%d,%d): native_gu_rows_q4 != native_gu_rows", nt, t, rg.first, rg.second);
        }
    Out o(2, 640);
    CHECK(!cpu::native_gu_rows_q4(f, q4.data(), ap, 2, o.ptr, 0, 640, cpu::NativeArithmetic::WindowInvariant), "taken under WindowInvariant");
    CHECK(!cpu::native_gu_rows_q4(f, nullptr, ap, 2, o.ptr, 0, 640, cpu::NativeArithmetic::Default), "taken without a side copy");
    std::printf("dispatch: %d range calls taken by the Q4-like rows and bit-equal to native_gu_rows (switch %s, mt_min %d)\n", taken, on ? "on" : "off", cpu::native_gu_mt_min(21));
}

int run_dispatch_hash() {
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(21, 20, 2560, 640, f, err)) {
        std::printf("native_fmt refused: %s\n", err.c_str());
        return 1;
    }
    std::mt19937 rng(99);
    std::vector<uint8_t> blob(f.bytes + 64);
    for (auto& b : blob) b = (uint8_t) rng();
    const int nb = 2560 / 256;
    for (int r = 0; r < 2 * 640; ++r)
        for (int i = 0; i < nb; ++i) {
            const uint16_t d = rand_half(rng);
            std::memcpy(&blob[(size_t) r * f.gu_row + (size_t) i * kBlock], &d, 2);
        }
    std::vector<uint8_t> q4(cpu::iq3s_q4_gu_bytes(f) + 64);
    cpu::iq3s_q4_repack_gu(f, blob.data(), q4.data());
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(2560);
    std::vector<std::vector<uint8_t>> act(6, std::vector<uint8_t>(f.act_bytes + 64));
    const void* ap[6];
    for (int t = 0; t < 6; ++t) {
        for (auto& v : x) v = nd(rng);
        cpu::native_quant_act(f, x.data(), act[(size_t) t].data());
        ap[t] = act[(size_t) t].data();
    }
    uint64_t h = 1469598103934665603ull;
    const cpu::Iq3sQ4Counters c0 = cpu::iq3s_q4_counters();
    for (int nt = 1; nt <= 6; ++nt)
        for (const auto& rg : {std::pair<int, int>{0, 640}, std::pair<int, int>{5, 133}, std::pair<int, int>{639, 640}}) {
            Out o(nt, 640);
            if (!cpu::native_gu_rows_q4(f, q4.data(), ap, nt, o.ptr, rg.first, rg.second, cpu::NativeArithmetic::Default))
                cpu::native_gu_rows(f, blob.data(), ap, nt, o.ptr, rg.first, rg.second);
            for (int t = 0; t < nt; ++t)
                for (int r = rg.first; r < rg.second; ++r) {
                    uint32_t u;
                    std::memcpy(&u, &o.ptr[t][r], 4);
                    h = (h ^ u) * 1099511628211ull;
                }
        }
    const cpu::Iq3sQ4Counters c1 = cpu::iq3s_q4_counters();
    std::printf("dispatch: output hash %016llx  STRATA_CPU_Q4REPACK %g, repacked-kernel calls by token count:", (unsigned long long) h, cpu::iq3s_q4_budget_gib());
    for (int t = 1; t <= cpu::kIq3sQ4MaxTokens; ++t) std::printf(" %d:%llu", t, (unsigned long long) (c1.calls[t] - c0.calls[t]));
    std::printf(" (ggml-order calls %llu)\n", (unsigned long long) (c1.ggml_calls - c0.ggml_calls));
    return 0;
}

int run_bench(int argc, char** argv) {
    int mb = 256, reps = 5;
    std::vector<int> nts = {1, 2, 3, 4};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--mb" && i + 1 < argc) mb = std::atoi(argv[++i]);
        else if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (a == "--nt" && i + 1 < argc) {
            nts.clear();
            for (char* p = argv[++i]; *p;) {
                nts.push_back(std::atoi(p));
                while (*p && *p != ',') ++p;
                if (*p == ',') ++p;
            }
        }
    }
    const int n = 2560, rows = 640, nb = n / 256;
    const cpu::NativeFmt f = make_fmt(n, rows);
    cpu::NativeFmt nf;   // the engine's own dispatch (ggml-cpu's dot for a lone token, the multi-token rows from two)
    std::string nerr;
    const bool have_nf = cpu::native_fmt(21, 20, n, rows, nf, nerr);
    const size_t q4b = cpu::iq3s_q4_gu_bytes(f);
    const int nexp = std::max(2, (int) ((size_t) mb * 1024 * 1024 / f.bytes));
    std::mt19937 rng(7);
    std::vector<uint8_t> w;
    fill_rows(w, 2 * rows * nexp, nb, rng);
    std::vector<uint8_t> q4(q4b * (size_t) nexp + 64);
    for (int e = 0; e < nexp; ++e) cpu::iq3s_q4_repack_gu(f, w.data() + (size_t) e * f.bytes, q4.data() + (size_t) e * q4b);
    Acts a;
    make_acts(a, kMaxNt, n, rng, 0);
    const int variant = cpu::iq256_variant();
    std::printf("iq3s_q4_parity --bench: IQ3_S gate/up, n %d, %d rows, %d experts (%.0f MiB IQ3_S, %.0f MiB repacked), one thread. INDICATIVE (this CPU, not the box's Zen 3)\n", n, rows, nexp,
                (double) nexp * (double) f.bytes / (1024 * 1024), (double) nexp * (double) q4b / (1024 * 1024));
    std::printf("%-3s %-22s %9s %12s %9s   (median of %d interleaved rounds; >1 is faster than the engine's rows)\n", "N", "kernel", "ms/expert", "us/block-row", "vs engine", reps);
    std::vector<float> ffbuf((size_t) kMaxNt * rows);
    float* ff[kMaxNt];
    for (int t = 0; t < kMaxNt; ++t) ff[t] = ffbuf.data() + (size_t) t * rows;
    const double block_rows = (double) nexp * rows * 2 * nb;
    for (int nt : nts) {
        if (nt < 1 || nt > cpu::kIq3sQ4MaxTokens) continue;
        std::vector<double> t_old, t_new, ratio, t_nat, ratio_nat;
        for (int r = 0; r < reps; ++r) {
            auto t0 = Clock::now();
            for (int e = 0; e < nexp; ++e) cpu::iq256_gu_rows_v(variant, 21, w.data() + (size_t) e * f.bytes, f.gu_row, f.up_off, n, a.ptr, nt, ff, 0, rows);
            const double to = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            t0 = Clock::now();
            for (int e = 0; e < nexp; ++e) cpu::iq3s_q4_gu_rows(false, f, q4.data() + (size_t) e * q4b, a.ptr, nt, ff, 0, rows);
            const double tn = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            if (have_nf) {
                t0 = Clock::now();
                for (int e = 0; e < nexp; ++e) cpu::native_gu_rows(nf, w.data() + (size_t) e * f.bytes, a.ptr, nt, ff, 0, rows);
                const double tg = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                t_nat.push_back(tg);
                ratio_nat.push_back(tg / tn);
            }
            t_old.push_back(to);
            t_new.push_back(tn);
            ratio.push_back(to / tn);
        }
        auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        std::printf("%-3d %-22s %9.3f %12.4f %9s\n", nt, "iq256_gu_rows (engine)", med(t_old) / nexp, med(t_old) * 1e3 / block_rows, "1.00");
        if (have_nf)
            std::printf("%-3d %-22s %9.3f %12.4f %9s   (the engine's dispatch today; the Q4-like rows are %.2fx of it)\n", nt, "native_gu_rows", med(t_nat) / nexp, med(t_nat) * 1e3 / block_rows, "-", med(ratio_nat));
        std::printf("%-3d %-22s %9.3f %12.4f %9.2f\n", nt, "Q4-like rows", med(t_new) / nexp, med(t_new) * 1e3 / block_rows, med(ratio));
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (!cpu::cpu_avx2_ok()) {
        std::printf("iq3s_q4_parity: no AVX2 on this CPU, skipped\n");
        return 77;
    }
    if (argc > 1 && std::string(argv[1]) == "--bench") return run_bench(argc, argv);
    if (argc > 1 && std::string(argv[1]) == "--dispatch") return run_dispatch_hash();
    // the store section needs the switch on: a few slots unless the caller chose (the budget is read once, on first use)
#if defined(_WIN32)
    if (std::getenv("STRATA_CPU_Q4REPACK") == nullptr) _putenv_s("STRATA_CPU_Q4REPACK", "0.0004");
#else
    setenv("STRATA_CPU_Q4REPACK", "0.0004", 0);
#endif
    std::mt19937 rng(20261203);
    for (int n : {256, 768, 2560}) {
        const int nb = n / 256, rows = 20;
        std::vector<uint8_t> w;
        fill_rows(w, 2 * rows, nb, rng);
        for (int am = 0; am < 3; ++am) {
            Acts a;
            make_acts(a, kMaxNt, n, rng, am);
            test_geometry(n, rows, w, a, am == 0 ? "random" : "extreme");
        }
    }
    for (int sgn_bits = 0; sgn_bits < 3; ++sgn_bits) {
        const int n = 512, nb = 2;
        int rows = 0;
        std::vector<uint8_t> half;
        fill_exhaustive(half, rows, nb, rng);
        std::vector<uint8_t> w(half.size() * 2);
        std::memcpy(w.data(), half.data(), half.size());
        std::memcpy(w.data() + half.size(), half.data(), half.size());
        if (sgn_bits == 1)
            for (size_t off = 0; off + kBlock <= w.size(); off += kBlock) std::memset(&w[off + 74], 0xff, 32);
        if (sgn_bits == 2)
            for (size_t off = 0; off + kBlock <= w.size(); off += kBlock) std::memset(&w[off + 74], 0x00, 32);
        for (int am = 1; am < 3; ++am) {
            Acts a;
            make_acts(a, kMaxNt, n, rng, am);
            test_geometry(n, rows, w, a, "exhaustive");
        }
    }
    test_repack_values(rng);
    test_store(rng);
    test_dispatch(rng);
    std::printf("iq3s_q4_parity: %ld token-row vectors compared bit for bit, %d failures\n", g_compared, g_fail);
    return g_fail == 0 ? 0 : 1;
}
