// src/core/dflash2_small_bench.cpp - time of each of the drafter's small kernels, back to back (graph-free), on dummy data.
//
//     dflash2_small_bench [iters]
#include "strata/kernels/dflash2.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

using namespace strata::kernels;

static float* dev(size_t n, float v = 0.5f) {
    float* p;
    cudaMalloc((void**) &p, n * 4);
    std::vector<float> h(n);
    for (size_t i = 0; i < n; ++i) h[i] = v * (float) ((i * 2654435761u >> 12) % 1000) / 1000.0f + 0.01f;
    cudaMemcpy(p, h.data(), n * 4, cudaMemcpyHostToDevice);
    return p;
}

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 200;
    const int N = 2560, B = 8, I = 7680;
    float *h = dev(B * N), *xn = dev(B * N), *o = dev(B * N), *dyn = dev(B * 640), *base = dev(4 * N), *gamma = dev(I), *gate = dev(B * I), *up = dev(B * I);
    float *q = dev(B * 4096), *k = dev(B * 1024), *qn = dev(B * 4096), *kb = dev(B * 1024), *tab = dev(B * 128), *xd = dev(5 * N / 32 * 8);
    float *kr = dev((size_t) 2064 * 1024), *vr = dev((size_t) 2064 * 1024), *lg = dev((size_t) 7 * 106299), *tv = dev(7 * 16), *scr = dev(7 * 64 * 32), *hp = dev(7 * 256);
    uint8_t* xq;
    cudaMalloc((void**) &xq, 5 * N * 8 + 4096);
    cudaMemset(xq, 1, 5 * N * 8);
    int32_t *pos, *tok, *outt;
    float* outp;
    cudaMalloc((void**) &pos, 64);
    cudaMalloc((void**) &tok, 7 * 16 * 4);
    cudaMalloc((void**) &outt, 64);
    cudaMalloc((void**) &outp, 64);
    int32_t hpos[16] = {100, 101, 102, 103, 104, 105, 106, 107};
    cudaMemcpy(pos, hpos, 64, cudaMemcpyHostToDevice);
    cudaMemset(tok, 0, 7 * 16 * 4);
    uint16_t* cb;
    cudaMalloc((void**) &cb, (size_t) 1000 * 256 * 2);
    cudaMemset(cb, 0, (size_t) 1000 * 256 * 2);
    float* part;
    cudaMalloc((void**) &part, (size_t) kDf2MaxChunks * 8 * 32 * 130 * 4);
    cudaMemset(part, 0, (size_t) kDf2MaxChunks * 8 * 32 * 130 * 4);
    uint8_t* w;
    cudaMalloc((void**) &w, (size_t) 640 * N * 34 / 32);
    cudaMemset(w, 1, (size_t) 640 * N * 34 / 32);
    float* y = dev(8 * 640);
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    auto time = [&](const char* name, const std::function<void()>& f) {
        f();
        cudaDeviceSynchronize();
        cudaEventRecord(a);
        for (int i = 0; i < iters; ++i) f();
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms;
        cudaEventElapsedTime(&ms, a, b);
        std::printf("%-28s %7.2f us\n", name, 1000.0 * ms / iters);
    };
    time("rms_quant (8 x 2560)", [&] { df2_rms_quant(h, gamma, xn, B, N, 1e-6f, xq, xd, nullptr); });
    time("conv_quant", [&] { df2_conv_quant(xn, dyn, 640, base, B, N, 16, xq, xd, nullptr); });
    time("conv_rms_quant", [&] { df2_conv_rms_quant(o, dyn, 640, base, h, gamma, xn, B, N, 16, 1e-6f, xq, xd, nullptr); });
    time("swiglu_quant (8 x 7680)", [&] { df2_swiglu_quant(gate, up, B, I, xq, xd, nullptr); });
    time("quant_rows (8 x 4096)", [&] { df2_quant_rows(q, 4096, B, xq, xd, nullptr); });
    time("norm_rope_qk", [&] { df2_norm_rope_qk(q, k, gamma, gamma, tab, qn, kb, B, 32, 8, 1e-6f, nullptr); });
    time("kv_ring (3 rows)", [&] { df2_kv_ring(k, k, gamma, pos, tab, kr, vr, 2064, 3, 8, 1e-6f, nullptr); });
    time("rope_table (8)", [&] { df2_rope_table(pos, 8, 10000.0f, tab, nullptr); });
    time("topk (7 x 106299)", [&] { df2_topk(lg, 106299, nullptr, 7, reinterpret_cast<uint32_t*>(scr), tv, tok, nullptr); });
    // STRATA_DF2_TOPK_REG: the register-resident top-k against the shared-memory one, bitwise and in microseconds (DF2_TOPK_REG_CHECK: a mismatch is printed and the exit code is 1)
    int bad = 0;
    {
        float *tv2, *tv1;
        int32_t *tk2, *tk1;
        float* cl = dev((size_t) 7 * 106299, 2.0f);   // more distinct values than the 16-valued bench logits: ties are rare
        cudaMalloc((void**) &tv1, 7 * 16 * 4); cudaMalloc((void**) &tv2, 7 * 16 * 4);
        cudaMalloc((void**) &tk1, 7 * 16 * 4); cudaMalloc((void**) &tk2, 7 * 16 * 4);
        std::vector<int32_t> map(106299);
        for (int i = 0; i < 106299; ++i) map[(size_t) i] = 3 * i + 1;
        int32_t* dmap;
        cudaMalloc((void**) &dmap, map.size() * 4);
        cudaMemcpy(dmap, map.data(), map.size() * 4, cudaMemcpyHostToDevice);
        for (int mode = 0; mode < 2; ++mode) {   // without and with an index map; the second pass has ties (every 7th logit equal)
            if (mode == 1) {
                std::vector<float> h((size_t) 7 * 106299);
                cudaMemcpy(h.data(), cl, h.size() * 4, cudaMemcpyDeviceToHost);
                for (size_t i = 0; i < h.size(); i += 7) h[i] = 1.5f;
                cudaMemcpy(cl, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
            }
            df2_topk_variant(0);
            df2_topk(cl, 106299, mode ? dmap : nullptr, 7, reinterpret_cast<uint32_t*>(scr), tv1, tk1, nullptr);
            df2_topk_variant(1);
            df2_topk(cl, 106299, mode ? dmap : nullptr, 7, reinterpret_cast<uint32_t*>(scr), tv2, tk2, nullptr);
            cudaDeviceSynchronize();
            std::vector<float> a(7 * 16), b2(7 * 16);
            std::vector<int32_t> ta(7 * 16), tb(7 * 16);
            cudaMemcpy(a.data(), tv1, a.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(b2.data(), tv2, b2.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(ta.data(), tk1, ta.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(tb.data(), tk2, tb.size() * 4, cudaMemcpyDeviceToHost);
            const bool same = std::memcmp(a.data(), b2.data(), a.size() * 4) == 0 && ta == tb;
            std::printf("topk_reg against topk (%s): %s\n", mode ? "index map, ties" : "no map", same ? "bitwise identical" : "DIFFERENT");
            bad += same ? 0 : 1;
        }
        df2_topk_variant(0);
        time("topk shared (7 x 106299)", [&] { df2_topk(cl, 106299, nullptr, 7, reinterpret_cast<uint32_t*>(scr), tv1, tk1, nullptr); });
        df2_topk_variant(1);
        time("topk register (7 x 106299)", [&] { df2_topk(cl, 106299, nullptr, 7, reinterpret_cast<uint32_t*>(scr), tv2, tk2, nullptr); });
        df2_topk_variant(-1);
    }
    time("select (7 rows)", [&] { df2_select(hp, tv, tok, cb, cb, 256, 7, tok, outt, outp, nullptr); });
    {   // --dflash-mtp-prefix: the selector's forced picks.  forced all -1 / null: bitwise the plain walk; forced = the walk's own first picks: bitwise the plain walk; a different token: that pick, probability 1
        int32_t* fd;
        cudaMalloc((void**) &fd, 7 * 4);
        std::vector<int32_t> fneg(7, -1);
        cudaMemcpy(fd, fneg.data(), 28, cudaMemcpyHostToDevice);
        auto walk = [&](const int32_t* forced, std::vector<int32_t>& ot, std::vector<float>& op) {
            cudaMemset(outt, 0, 64);
            cudaMemset(outp, 0, 64);
            df2_select(hp, tv, tok, cb, cb, 256, 7, tok, outt, outp, nullptr, false, forced);
            cudaDeviceSynchronize();
            ot.resize(7);
            op.resize(7);
            cudaMemcpy(ot.data(), outt, 28, cudaMemcpyDeviceToHost);
            cudaMemcpy(op.data(), outp, 28, cudaMemcpyDeviceToHost);
        };
        std::vector<int32_t> t0, t1, t2, t3;
        std::vector<float> p0, p1, p2, p3;
        walk(nullptr, t0, p0);
        walk(fd, t1, p1);
        std::vector<int32_t> fown(7, -1);
        fown[0] = t0[0];
        fown[1] = t0[1];
        cudaMemcpy(fd, fown.data(), 28, cudaMemcpyHostToDevice);
        walk(fd, t2, p2);
        std::vector<int32_t> fdiff(7, -1);
        fdiff[0] = t0[0] ^ 1;
        cudaMemcpy(fd, fdiff.data(), 28, cudaMemcpyHostToDevice);
        walk(fd, t3, p3);
        const bool a_ok = t0 == t1 && std::memcmp(p0.data(), p1.data(), 28) == 0;
        // forced to the walk's own picks: those two rows come out with probability 1 and the rest of the walk continues from the same tokens: tokens bitwise, probabilities of rows 2.. bitwise
        const bool b_ok = t0 == t2 && std::memcmp(p0.data() + 2, p2.data() + 2, 20) == 0 && p2[0] == 1.0f && p2[1] == 1.0f;
        const bool c_ok = t3[0] == fdiff[0] && p3[0] == 1.0f;
        std::printf("select forced picks: none -1 %s; own picks %s; other token %s\n", a_ok ? "bitwise the walk" : "DIFFERS", b_ok ? "same walk" : "DIFFERS", c_ok ? "fixed, probability 1" : "DIFFERS");
        bad += (a_ok && b_ok && c_ok) ? 0 : 1;
        cudaFree(fd);
    }
    time("conv (resid)", [&] { df2_conv(o, dyn, 640, base, h, h, B, N, 16, nullptr); });
    time("attention merge+quant only", [&] { df2_attention(q, kr, vr, kr, vr, pos, 2064, 2048, part, xq, xd, nullptr); });
    Df2Mat m{w, y, 640};
    time("gemm 640 x 2560 (tiny)", [&] { df2_gemm(&m, 1, xq, xd, N, 8, nullptr); });
    time("gemm 640 x 2560, 7 columns", [&] { df2_gemm(&m, 1, xq, xd, N, 7, nullptr); });   // what a sub-8-column launch costs (the fork's NCOLS template targets this; Q8 path only)
    time("gemm 640 x 2560, 3 columns", [&] { df2_gemm(&m, 1, xq, xd, N, 3, nullptr); });
    // STRATA_DF2_GEMM_NCOLS: the column-specialised rows kernels against the 8-column ones, bitwise per output and in microseconds, for the Q8 plane (the generic rows table) and the Q4_0 plane
    // (the picks of df2_q4_auto) at 1..7 columns; 640 rows (the selector / convolution size) and 2560 rows (the context projection size)
    for (int q4 = 0; q4 < 2; ++q4)
        for (int rows : {640, 2560}) {
            const size_t wbytes = (size_t) rows * N / (q4 ? 2 : 1) + (size_t) rows * (N / 32) * 2;
            uint8_t* wq;
            cudaMalloc((void**) &wq, wbytes);
            std::vector<uint8_t> hw(wbytes);
            for (size_t i = 0; i < wbytes; ++i) hw[i] = (uint8_t) ((i * 2654435761u) >> 13);
            // sane fp16 scales (the last rows * N / 32 halves): 0x3000 .. 0x3400
            uint16_t* sc = reinterpret_cast<uint16_t*>(hw.data() + (size_t) rows * N / (q4 ? 2 : 1));
            for (size_t i = 0; i < (size_t) rows * (N / 32); ++i) sc[i] = (uint16_t) (0x3000 + (i % 1024));
            cudaMemcpy(wq, hw.data(), wbytes, cudaMemcpyHostToDevice);
            float* yo;
            cudaMalloc((void**) &yo, (size_t) 8 * rows * 4);
            Df2Mat mm{wq, yo, rows, q4 == 1};
            for (int nc : {1, 3, 7}) {
                std::vector<float> ya((size_t) nc * rows), yb((size_t) nc * rows);
                df2_gemm_ncols(0);
                cudaMemset(yo, 0, (size_t) 8 * rows * 4);
                df2_gemm(&mm, 1, xq, xd, N, nc, nullptr);
                cudaDeviceSynchronize();
                cudaMemcpy(ya.data(), yo, ya.size() * 4, cudaMemcpyDeviceToHost);
                df2_gemm_ncols(1);
                cudaMemset(yo, 0, (size_t) 8 * rows * 4);
                df2_gemm(&mm, 1, xq, xd, N, nc, nullptr);
                cudaDeviceSynchronize();
                cudaMemcpy(yb.data(), yo, yb.size() * 4, cudaMemcpyDeviceToHost);
                const bool same = std::memcmp(ya.data(), yb.data(), ya.size() * 4) == 0;
                bad += same ? 0 : 1;
                char nm0[80], nm1[80];
                std::snprintf(nm0, sizeof nm0, "gemm %s %d rows x %d cols, 8-col kernel", q4 ? "Q4" : "Q8", rows, nc);
                std::snprintf(nm1, sizeof nm1, "gemm %s %d rows x %d cols, NCOLS kernel", q4 ? "Q4" : "Q8", rows, nc);
                df2_gemm_ncols(0);
                time(nm0, [&] { df2_gemm(&mm, 1, xq, xd, N, nc, nullptr); });
                df2_gemm_ncols(1);
                time(nm1, [&] { df2_gemm(&mm, 1, xq, xd, N, nc, nullptr); });
                std::printf("    NCOLS against 8-column: %s\n", same ? "bitwise identical" : "DIFFERENT");
            }
            df2_gemm_ncols(-1);
            cudaFree(wq);
            cudaFree(yo);
        }
    std::printf("dflash2_small_bench: %s\n", bad ? "a variant DIFFERS" : "ok");
    return bad ? 1 : 0;
}
