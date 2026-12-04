// tests/core/rdna_q3k_decode_test.cpp - the Q3_K weight decode of the RDNA3 wave32 GEMV (STRATA_RDNA_Q3K=1, rdna_kq_kernel<11, NC>,
// strata/kernels/rdna_q3k_decode.hpp) against the quant layer's dequant_row, block by block.
//
// For random 110-byte blocks (every byte random, a normal fp16 d) and every lane 0..31 of the kernel (group j = lane / 4, values
// l0 .. l0 + 7 with l0 = 8 (lane % 4)), the eight weights the kernel feeds its dot4 (two words of signed bytes, times the lane's scale
// and d) must equal the eight dequantized values at index 32 j + l0 + i.  Also on blocks placed at 2-byte (not 4-byte) alignment, as
// consecutive 110-byte blocks are.  Host only; the GPU side is engine/src/kernels/rdna_mmvq_parity.cpp (Q3_K row, needs STRATA_RDNA_Q3K=1).
#include "strata/kernels/rdna_q3k_decode.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace k = strata::kernels;

static float half_to_float(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e == 0) {
        const float f = std::ldexp((float) m, -24);
        return s ? -f : f;
    }
    const uint32_t u = s | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

int main() {
    uint64_t st = 0x9E3779B97F4A7C15ull;
    auto next = [&]() { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st; };
    long long checked = 0, bad = 0;
    for (int pass = 0; pass < 2; ++pass) {
        const size_t off = pass ? 2 : 0;   // the block's address mod 4
        for (int it = 0; it < 4000; ++it) {
            std::vector<uint8_t> buf(110 + 8);
            uint8_t* blk = buf.data() + off;
            for (int i = 0; i < 110; ++i) blk[i] = (uint8_t) (next() & 0xff);
            const uint64_t x = next();
            const uint16_t h = (uint16_t) ((((x >> 40) & 1) << 15) | ((5u + (x >> 8) % 8u) << 10) | (x & 0x3ffu));
            std::memcpy(blk + 108, &h, 2);
            float ref[256];
            if (!strata::quant::dequant_row(strata::quant::Type::Q3_K, blk, ref, 256)) {
                std::printf("rdna_q3k_decode_test: dequant_row does not handle Q3_K -> FAIL\n");
                return 1;
            }
            const float d = half_to_float(h);
            for (int lane = 0; lane < 32; ++lane) {
                const int j = lane >> 2, l0 = (lane & 3) * 8;
                const uint8_t* qp = blk + 32 + 32 * (j >> 2) + l0;
                const uint8_t* hp = blk + l0;
                const uint32_t w[2] = {k::rq3k_w4(k::rq3k_ld32(qp), k::rq3k_ld32(hp), j),
                                       k::rq3k_w4(k::rq3k_ld32(qp + 4), k::rq3k_ld32(hp + 4), j)};
                const int sc = k::rq3k_scale(blk + 96, 2 * j + (l0 >> 4));
                for (int i = 0; i < 8; ++i) {
                    const int wv = (int8_t) ((w[i >> 2] >> (8 * (i & 3))) & 0xff);
                    const float got = d * (float) sc * (float) wv;
                    const float want = ref[32 * j + l0 + i];
                    ++checked;
                    if (!(std::fabs(got - want) <= 1e-6f * std::fabs(d) * 128.f)) {
                        if (bad < 8) std::printf("  MISMATCH off %zu lane %d i %d: got %.9g want %.9g\n", off, lane, i, got, want);
                        ++bad;
                    }
                }
            }
        }
    }
    std::printf("rdna_q3k_decode_test: %lld weights checked (8000 blocks x 32 lanes x 8, two alignments), %lld mismatches -> %s\n", checked, bad,
                bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 1;
}
