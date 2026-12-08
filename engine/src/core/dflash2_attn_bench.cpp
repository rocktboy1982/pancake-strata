// src/core/dflash2_attn_bench.cpp - the drafter's attention (kernels/dflash2.hpp df2_attention) on random K/V: time per call and GB/s of K/V read.
//
//     dflash2_attn_bench [iters] [context]
#include "strata/kernels/dflash2.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// host fp32 -> fp16 bits, round to nearest even (the device's __float2half_rn), and the exact widening back
static uint16_t f2h(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sg = (x >> 16) & 0x8000u;
    int e = (int) ((x >> 23) & 255) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (((x >> 23) & 255) == 255) return (uint16_t) (sg | 0x7c00u | (m ? 0x200u : 0));
    if (e >= 31) return (uint16_t) (sg | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t) sg;
        m |= 0x800000u;
        const int sh = 14 - e;
        uint32_t h = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (h & 1))) ++h;
        return (uint16_t) (sg | h);
    }
    uint32_t h = ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) ++h;
    return (uint16_t) (sg | h);
}
static float h2f(uint16_t h) {
    const uint32_t sg = (uint32_t) (h & 0x8000u) << 16, ex = (h >> 10) & 31u, mn = h & 1023u;
    uint32_t b;
    if (ex == 0) {
        if (mn == 0) b = sg;
        else { int e = -1; uint32_t m2 = mn; do { ++e; m2 <<= 1; } while (!(m2 & 1024u)); b = sg | ((uint32_t) (127 - 15 - e) << 23) | ((m2 & 1023u) << 13); }
    } else if (ex == 31) b = sg | 0x7f800000u | (mn << 13);
    else b = sg | ((ex + 112u) << 23) | (mn << 13);
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 100;
    const int ctx = argc > 2 ? std::atoi(argv[2]) : 2047;
    const int ring = 2064;
    using namespace strata::kernels;
    float *q, *kr, *vr, *kb, *vb, *part, *out;
    int32_t* pos;
    cudaMalloc((void**) &q, 8 * 32 * 128 * 4);
    cudaMalloc((void**) &kr, (size_t) ring * 1024 * 4);
    cudaMalloc((void**) &vr, (size_t) ring * 1024 * 4);
    cudaMalloc((void**) &kb, 8 * 1024 * 4);
    cudaMalloc((void**) &vb, 8 * 1024 * 4);
    cudaMalloc((void**) &part, (size_t) kDf2MaxChunks * 8 * 32 * 130 * 4);
    cudaMalloc((void**) &out, 8 * 32 * 128 * 4);
    float* xdb;
    cudaMalloc((void**) &xdb, 8 * 128 * 4);
    cudaMalloc((void**) &pos, 4);
    std::vector<float> h((size_t) ring * 1024);
    for (size_t i = 0; i < h.size(); ++i) h[i] = (float) ((int) (i * 2654435761u >> 20) % 2001 - 1000) / 1000.0f;
    cudaMemcpy(kr, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(vr, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(q, h.data(), 8 * 32 * 128 * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(kb, h.data(), 8 * 1024 * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(vb, h.data(), 8 * 1024 * 4, cudaMemcpyHostToDevice);
    const int32_t s = ctx + 5000;
    cudaMemcpy(pos, &s, 4, cudaMemcpyHostToDevice);
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    std::vector<unsigned char> ref_q, ref_d;
    for (int v : {0, 1, 2, 3}) {
        df2_attention_variant(v);
        df2_attention(q, kr, vr, kb, vb, pos, ring, 2048, part, out, xdb, nullptr);
        cudaDeviceSynchronize();
        cudaEventRecord(a);
        for (int i = 0; i < iters; ++i) df2_attention(q, kr, vr, kb, vb, pos, ring, 2048, part, out, xdb, nullptr);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms;
        cudaEventElapsedTime(&ms, a, b);
        std::vector<float> o(8 * 128);
        cudaMemcpy(o.data(), xdb, o.size() * 4, cudaMemcpyDeviceToHost);
        std::vector<unsigned char> hq(8 * 4096), hd(8 * 128 * 4);
        cudaMemcpy(hq.data(), out, hq.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(hd.data(), xdb, hd.size(), cudaMemcpyDeviceToHost);
        if (v == 0) { ref_q = hq; ref_d = hd; }
        const bool same = (v == 1 || v == 2 || v == 3) ? true : (hq == ref_q && hd == ref_d);
        double sum = 0;
        for (float x : o) sum += x;
        const double kv_bytes = 2.0 * (ctx + 8) * 1024 * 4;
        std::printf("variant %d: %.1f us per call, K/V %.1f GB/s   (checksum %.6f) %s\n", v, 1000.0 * ms / iters, kv_bytes * iters / (ms / 1000.0) / 1e9, sum,
                    v == 0 ? "reference" : (v >= 1 && v <= 3) ? "(part skipped)" : same ? "bitwise = variant 0" : "DIFFERS");
    }
    // STRATA_DF2_RING_F16 parity: the attention over an fp16 ring is bitwise the attention over an fp32 ring holding the rounded values (the widening is exact), and its distance to the
    // attention over the unrounded ring is bounded by the fp16 rounding of K and V (relative 2^-11 each; the output is planar-quantized int8 plus a scale, so the bound is on the int8 codes)
    {
        df2_attention_variant(0);
        std::vector<uint16_t> hh(h.size());
        std::vector<float> hr(h.size());
        for (size_t i = 0; i < h.size(); ++i) { hh[i] = f2h(h[i]); hr[i] = h2f(hh[i]); }
        uint16_t *k16, *v16;
        float *kround, *vround;
        cudaMalloc((void**) &k16, hh.size() * 2);
        cudaMalloc((void**) &v16, hh.size() * 2);
        cudaMalloc((void**) &kround, hr.size() * 4);
        cudaMalloc((void**) &vround, hr.size() * 4);
        cudaMemcpy(k16, hh.data(), hh.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(v16, hh.data(), hh.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(kround, hr.data(), hr.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(vround, hr.data(), hr.size() * 4, cudaMemcpyHostToDevice);
        auto run = [&](auto&& call, std::vector<unsigned char>& oq, std::vector<float>& od) {
            call();
            cudaDeviceSynchronize();
            oq.resize(8 * 4096);
            od.resize(8 * 128);
            cudaMemcpy(oq.data(), out, oq.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(od.data(), xdb, od.size() * 4, cudaMemcpyDeviceToHost);
        };
        std::vector<unsigned char> q16, qr, q32;
        std::vector<float> d16, dr, d32;
        run([&] { df2_attention_f16(q, k16, v16, kb, vb, pos, ring, 2048, part, out, xdb, nullptr); }, q16, d16);
        run([&] { df2_attention(q, kround, vround, kb, vb, pos, ring, 2048, part, out, xdb, nullptr); }, qr, dr);
        run([&] { df2_attention(q, kr, vr, kb, vb, pos, ring, 2048, part, out, xdb, nullptr); }, q32, d32);
        const bool bit = q16 == qr && std::memcmp(d16.data(), dr.data(), d16.size() * 4) == 0;
        int maxdq = 0;
        double maxrel = 0;
        for (size_t i = 0; i < q16.size(); ++i) maxdq = std::max(maxdq, std::abs((int) (int8_t) q16[i] - (int) (int8_t) q32[i]));
        for (size_t i = 0; i < d16.size(); ++i) maxrel = std::max(maxrel, (double) std::fabs(d16[i] - d32[i]) / std::max(1e-12, (double) std::fabs(d32[i])));
        std::printf("fp16 ring: against an fp32 ring of the rounded values: %s; against the unrounded ring: max |int8 code diff| %d, max relative scale diff %.3g\n", bit ? "bitwise identical" : "DIFFERS", maxdq, maxrel);
        // timing of the two layouts
        cudaEvent_t t0, t1;
        cudaEventCreate(&t0);
        cudaEventCreate(&t1);
        float ms32, ms16;
        cudaEventRecord(t0);
        for (int i = 0; i < iters; ++i) df2_attention(q, kr, vr, kb, vb, pos, ring, 2048, part, out, xdb, nullptr);
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        cudaEventElapsedTime(&ms32, t0, t1);
        cudaEventRecord(t0);
        for (int i = 0; i < iters; ++i) df2_attention_f16(q, k16, v16, kb, vb, pos, ring, 2048, part, out, xdb, nullptr);
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        cudaEventElapsedTime(&ms16, t0, t1);
        std::printf("fp16 ring: %.1f us per call against %.1f us for fp32\n", 1000.0 * ms16 / iters, 1000.0 * ms32 / iters);
        if (!bit) return 1;
    }
    return 0;
}
