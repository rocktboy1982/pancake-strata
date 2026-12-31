// tests/hip/attn_pairs.cpp - the prompt attention of gfx1100 for two queries at a time (src/kernels/cuda/attn_pf_gfx1100.cuh) against
// FP64 on the host, next to the general matrix-core program it stands in for (STRATA_PA_FAST=1, both with q and p as one FP16 number).  Synthetic data, no
// model.
//
// Checks: the error against FP64 is no larger than the general program's, or not much; a query's bits do not depend on the queries around it; nothing is
// written behind a row or behind the scratch memory.  Cases: 0 to 2,051 cells a query, 1 to 1,001 queries, flat and very peaked weights, a growing maximum,
// pages that are not resident (their cells get no weight), scales that are NaN where no cell is, values far below 1.
// --off: STRATA_PA_PAIRS=0.  The scratch memory that the prompt path now always passes must then change nothing: the general program's bits, all of them.
//
//   hip_attn_pairs [--off] [--time]     exit 0: passed; 1: failed; 77: not a gfx1100 card, or a build for another shape than Qwen4-35B-A3B's
#include "strata/core/geometry.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace {
constexpr int64_t KV = 2, G = 8, H = KV * G, D = 256, CAP = 2064, LD = H * D + 64;
void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "hip_attn_pairs: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
}
struct Buffer {
    void* p = nullptr;
    size_t bytes;
    explicit Buffer(size_t n) : bytes(n) { ck(cudaMalloc(&p, n + 64), "malloc"); ck(cudaMemset(p, 0xd3, n + 64), "memset"); }
    template <class T> explicit Buffer(const std::vector<T>& h) : Buffer(h.size() * sizeof(T)) { ck(cudaMemcpy(p, h.data(), bytes, cudaMemcpyHostToDevice), "upload"); }
    ~Buffer() { cudaFree(p); }
    template <class T> T* as() const { return static_cast<T*>(p); }
    template <class T> std::vector<T> host() const { std::vector<T> h(bytes / sizeof(T)); ck(cudaMemcpy(h.data(), p, bytes, cudaMemcpyDeviceToHost), "read"); return h; }
    bool guarded() const {      // the 64 bytes behind it are as they were
        unsigned char v[64];
        ck(cudaMemcpy(v, static_cast<char*>(p) + bytes, 64, cudaMemcpyDeviceToHost), "guard");
        return std::all_of(v, v + 64, [](unsigned char c) { return c == 0xd3; });
    }
};
void setting(const char* key, const char* value) {      // null: unset
#ifdef _WIN32
    if (_putenv_s(key, value ? value : "")) std::exit(2);
#else
    if (value ? setenv(key, value, 1) : unsetenv(key)) std::exit(2);
#endif
}
uint16_t half(float v) { const _Float16 h = (_Float16) v; uint16_t u; std::memcpy(&u, &h, 2); return u; }
float full(uint16_t u) { _Float16 h; std::memcpy(&h, &u, 2); return (float) h; }

struct Case { const char* name; int64_t context, queries; float peak; bool growing; float value_size = 0.02f; bool holes = false; };
int run(const Case& c, bool time, bool off) {
    std::mt19937 rng(77u + (unsigned) c.context + (unsigned) c.queries * 13u);
    std::normal_distribution<float> nd(0, 1);
    std::uniform_real_distribution<float> ud(0.5f, 1.5f);
    const int64_t pages = c.context / 4 + 1, rows = pages * KV * 4, nq = c.queries;
    std::vector<int8_t> key((size_t) (rows * D)), value(key.size());
    for (auto& v : key) v = (int8_t) (rng() % 255 - 127);
    for (auto& v : value) v = (int8_t) (rng() % 255 - 127);
    std::vector<uint16_t> key_scale((size_t) (rows * 4)), value_scale(key_scale.size());
    for (size_t i = 0; i < key_scale.size(); ++i) {      // growing: the later the cell, the longer its key
        const float at = (float) (i / 32) / (float) pages;
        key_scale[i] = half(0.016f * ud(rng) * (c.growing ? 0.05f + 2.0f * at : 1.0f));
        value_scale[i] = half(c.value_size * ud(rng));
    }
    std::vector<int32_t> table((size_t) pages), ids((size_t) (nq * CAP), 0), steps((size_t) (nq * k::kStepCount), 0);
    for (int64_t i = 0; i < pages; ++i) table[(size_t) i] = c.holes && rng() % 5 == 0 ? -1 : (int32_t) (pages - 1 - i);
    if (c.context % 4 == 0)      // then the last page, the first one in memory, has no cell: whatever is read there for a missing cell must not count, not even a NaN
        for (int64_t i = 0; i < KV * 4 * 4; ++i) key_scale[(size_t) i] = value_scale[(size_t) i] = 0x7e00;
    const int edge[] = {2051, 0, 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 2050};
    for (int64_t t = 0; t < nq; ++t) {
        const int64_t some = c.context < 2060 || nq < 64 ? edge[t % 14] : 2048 + t % 4, w = std::min(some, c.context);
        steps[(size_t) (t * k::kStepCount + k::kStepWidth)] = (int32_t) w;
        const int64_t from = w ? (int64_t) (rng() % (uint64_t) (c.context / std::max<int64_t>(w, 1))) : 0;
        for (int64_t i = 0; i < w; ++i) ids[(size_t) (t * CAP + i)] = (int32_t) std::min(from + i * (c.context / w), c.context - 1);
    }
    std::vector<float> q((size_t) (nq * H * D)), qf((size_t) (nq * H * 2 * D));
    for (auto& v : q) v = nd(rng) * c.peak;
    if (nq > 2) std::fill(q.begin() + 2 * H * D, q.begin() + 3 * H * D, 0.0f);
    for (auto& v : qf) v = nd(rng) * 2.0f;
    k::QsaAttnPools p;
    Buffer dk(key), dv(value), dks(key_scale), dvs(value_scale), dt(table), di(ids), ds(steps), dq(q), dqf(qf);
    p.k_q = dk.as<int8_t>(); p.v_q = dv.as<int8_t>(); p.k_scale = dks.as<uint16_t>(); p.v_scale = dvs.as<uint16_t>(); p.page_table = dt.as<int32_t>();
    Buffer scratch((size_t) nq * H * D * 4), general((size_t) (nq * LD) * 2), pairs(general.bytes), shifted(general.bytes);
    const k::QsaShapes s = k::qsa_real_shapes();
    auto call = [&](const Buffer& o, int64_t skip, bool own) {
        return k::qsa_prompt_attn_batch_gated(dq.as<float>() + skip * H * D, p, di.as<int32_t>() + skip * CAP, ds.as<int32_t>() + skip * k::kStepCount, CAP, s,
                                              dqf.as<float>() + skip * H * 2 * D, o.as<uint16_t>() + skip * LD, LD, nq - skip, nullptr, nullptr, own ? scratch.p : nullptr, scratch.bytes);
    };
    if (!call(general, 0, false) || !call(pairs, 0, true) || (nq > 1 && !call(shifted, 1, true))) { std::printf("  %-12s FAIL: refused\n", c.name); return 1; }
    ck(cudaDeviceSynchronize(), "run");
    const auto a = general.host<uint16_t>(), b = pairs.host<uint16_t>(), z = shifted.host<uint16_t>();
    int64_t outside = 0, moved = 0, same = 0;
    for (int64_t t = 0; t < nq; ++t) {
        for (int64_t i = H * D; i < LD; ++i) outside += b[(size_t) (t * LD + i)] != 0xd3d3;
        if (t && !off) moved += std::memcmp(&b[(size_t) (t * LD)], &z[(size_t) (t * LD)], H * D * 2) != 0;
        same += std::memcmp(&a[(size_t) (t * LD)], &b[(size_t) (t * LD)], H * D * 2) == 0;
    }
    double e_general = 0, e_pairs = 0, size = 0;
    bool finite = true;
    std::vector<double> x((size_t) CAP), sum((size_t) D);
    for (int64_t t = 0; t < nq; t += std::max<int64_t>(1, nq / 42))
        for (int64_t h = 0; h < H; ++h) {
            const int64_t w = steps[(size_t) (t * k::kStepCount + k::kStepWidth)], kvh = h / G;
            double top = -INFINITY, all = 0;
            auto here = [&](int64_t i) { return table[(size_t) (ids[(size_t) (t * CAP + i)] / 4)] >= 0; };
            auto row = [&](int64_t i) { const int32_t cell = ids[(size_t) (t * CAP + i)]; return (table[(size_t) (cell / 4)] * KV + kvh) * 4 + cell % 4; };
            for (int64_t i = 0; i < w; ++i) {
                double v = 0;
                if (!here(i)) continue;
                for (int64_t d = 0; d < D; ++d) v += (double) q[(size_t) ((t * H + h) * D + d)] * key[(size_t) (row(i) * D + d)] * (double) full(key_scale[(size_t) (row(i) * 4 + d / 64)]);
                x[(size_t) i] = v / 16.0; top = std::max(top, x[(size_t) i]);
            }
            std::fill(sum.begin(), sum.end(), 0.0);
            for (int64_t i = 0; i < w; ++i) {
                if (!here(i)) continue;
                const double e = std::exp(x[(size_t) i] - top);
                all += e;
                for (int64_t d = 0; d < D; ++d) sum[(size_t) d] += e * value[(size_t) (row(i) * D + d)] * (double) full(value_scale[(size_t) (row(i) * 4 + d / 64)]);
            }
            for (int64_t d = 0; d < D; ++d) {
                const double r = (all > 0 ? sum[(size_t) d] / all : 0.0) / (1.0 + std::exp(-(double) qf[(size_t) ((t * H + h) * 2 * D + D + d)]));
                const float g = full(a[(size_t) (t * LD + h * D + d)]), o = full(b[(size_t) (t * LD + h * D + d)]);
                finite = finite && std::isfinite(o);
                e_general += (g - r) * (g - r); e_pairs += (o - r) * (o - r); size += r * r;
            }
        }
    const double eg = std::sqrt(e_general / std::max(size, 1e-300)), ep = std::sqrt(e_pairs / std::max(size, 1e-300));
    const bool ok = finite && outside == 0 && moved == 0 && scratch.guarded() && pairs.guarded() && ep <= std::max(1.5 * eg, 1e-3) && (off ? same == nq : same < nq);
    std::printf("  %-12s %6lld cells %5lld queries: %s  error %.2g, the general program's %.2g", c.name, (long long) c.context, (long long) nq, ok ? "PASS" : "FAIL", ep, eg);
    if (outside || moved) std::printf("  (%lld words outside, %lld queries depend on others)", (long long) outside, (long long) moved);
    if (!off && same == nq) std::printf("  (the same bits: did it run?)");
    if (off) std::printf("  (%lld of %lld queries have the general program's bits)", (long long) same, (long long) nq);
    if (time) {
        double ms[2];
        for (int own = 0; own < 2; ++own) {
            ck(cudaDeviceSynchronize(), "sync");
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 50; ++i) call(pairs, 0, own != 0);
            ck(cudaDeviceSynchronize(), "sync");
            ms[own] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 50;
        }
        std::printf("   %.2f -> %.2f ms", ms[0], ms[1]);
    }
    std::printf("\n");
    return ok ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
    bool time = false, off = false;
    for (int i = 1; i < argc; ++i) { time = time || std::strcmp(argv[i], "--time") == 0; off = off || std::strcmp(argv[i], "--off") == 0; }
    setting("STRATA_HIP_WMMA", "1");
    setting("STRATA_PA_FAST", "1");
    setting("STRATA_PF_SWITCH_MIN_T", nullptr);
    setting("STRATA_PA_PAIRS", off ? "0" : nullptr);
    if (strata::core::kCompiledGeometry.n_head != H || strata::core::kCompiledGeometry.n_head_kv != KV) {
        std::printf("hip_attn_pairs: skipped, this build has %d query heads for %d KV heads, the program is for 16 and 2\n",
                    (int) strata::core::kCompiledGeometry.n_head, (int) strata::core::kCompiledGeometry.n_head_kv);
        return 77;
    }
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess || !k::gfx_arch_is(prop.gcnArchName, "gfx1100")) {
        std::printf("hip_attn_pairs: skipped, not a gfx1100 card\n");
        return 77;
    }
    const Case cases[] = {{"short", 40, 29, 1, false},       {"one", 5000, 1, 1, false},       {"odd", 5000, 3, 1, false},       {"flat", 30000, 1001, 0.02f, false},
                          {"normal", 30000, 1001, 1, false}, {"peaked", 30000, 1001, 8, false}, {"growing", 30000, 1000, 2, true}, {"short grows", 2051, 280, 8, true},
                          {"holes", 5000, 301, 1, false, 0.02f, true}, {"small values", 30000, 301, 1, false, 5e-4f}};
    int bad = 0;
    for (const Case& c : cases) bad += run(c, time, off);
    std::printf("hip_attn_pairs%s: %s\n", off ? " --off" : "", bad ? "FAILURES" : "passed");
    return bad ? 1 : 0;
}
