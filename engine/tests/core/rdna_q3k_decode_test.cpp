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

int part2_repack_hoist_exact();   // below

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
    const int rc2 = part2_repack_hoist_exact();
    return bad == 0 && rc2 == 0 ? 0 : 1;
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// STRATA_RDNA_Q3K_REPACK / _HOIST / =exact: host models of the generic kernel and of the wave32 kernel's lane arithmetic, bit for bit.
//   * the generic model is written from the generic kernel's own formulas (native_mmvq.cu q3_q8_dot / q3_q8_dot_impl, native_q3_k_mmvq_kernel,
//     warp_sum), on bytes, with none of the rq3k_* helpers
//   * the exact model is the wave32 kernel's lane loop (rdna_q3k_kernel<NC, true, ...>) with the helpers, ending in the xor-order lane reduction
//   * the fast model is rdna_kq_kernel<11> / rdna_q3k_kernel<NC, false, ...>: with fmaf, DPP-order reduction
// The float operations are done by the same C++ operators in both models, so a different contraction of the compiler cannot differ between them
// here; what is tested is the term, accumulator and reduction ORDER, and the integer decode (generic: bytes; kernel: the rq3k_ words).
namespace {

float h2f(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e == 0) { const float f = std::ldexp((float) m, -24); return s ? -f : f; }
    const uint32_t u = s | ((e + 112) << 23) | (m << 13);
    float f; std::memcpy(&f, &u, 4); return f;
}
struct XBlk { float d8; int8_t qs[32]; };   // one q8_1 block (its fp16 scale, as float)
uint32_t ldw(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
int dot4_bytes(uint32_t a, uint32_t b) {
    int s = 0;
    for (int i = 0; i < 4; ++i) s += (int) (int8_t) ((a >> (8 * i)) & 0xff) * (int) (int8_t) ((b >> (8 * i)) & 0xff);
    return s;
}

// generic kernel: one row, one column
float generic_model(const uint8_t* row, const XBlk* x, int nsb) {
    float tmp[128];
    for (int tid = 0; tid < 128; ++tid) {
        const int iqs = tid % 16;
        float t = 0.0f;
        for (int kbx = tid / 16; kbx < nsb; kbx += 8) {
            const uint8_t* b = row + (size_t) kbx * 110;
            const int bq8_offset = 4 * (iqs / 8), scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
            const float d3 = h2f((uint16_t) (b[108] | (b[109] << 8)));
            const int vl = (int) ldw(b + 32 + 4 * iqs);
            const int vh = ~(int) ldw(b + 4 * (iqs % 8)) >> bq8_offset;
            float sumf = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const XBlk& xb = x[(size_t) kbx * 8 + bq8_offset + i];
                uint32_t u; std::memcpy(&u, xb.qs + 4 * (iqs % 8), 4);
                const int isc = scale_offset + 2 * i, isc_low = isc % 8, sh_low = 4 * (isc / 8);
                const int sc_low = (b[96 + isc_low] >> sh_low) & 0xf;
                const int isc_high = isc % 4, sh_high = 2 * (isc / 4);
                const int sc_high = ((b[96 + 8 + isc_high] >> sh_high) & 3) << 4;
                const int sc = (sc_low | sc_high) - 32;
                const uint32_t vil = ((uint32_t) vl >> (2 * i)) & 0x03030303u, vih = (uint32_t) (((vh >> i) << 2) & 0x04040404);
                uint32_t vi = 0;
                for (int by = 0; by < 4; ++by) {   // v_sub_i8 saturating per byte (the values stay in -4..3)
                    int d = (int) ((vil >> (8 * by)) & 0xff) - (int) ((vih >> (8 * by)) & 0xff);
                    d = d < -128 ? -128 : d > 127 ? 127 : d;
                    vi |= (uint32_t) (d & 0xff) << (8 * by);
                }
                sumf += xb.d8 * (float) (dot4_bytes(vi, u) * sc);
            }
            t += d3 * sumf;
        }
        tmp[tid] = t;
    }
    float v[32];
    for (int l = 0; l < 32; ++l) { v[l] = tmp[l]; v[l] += tmp[32 + l]; v[l] += tmp[64 + l]; v[l] += tmp[96 + l]; }
    for (int off = 16; off > 0; off >>= 1) {   // warp_sum: x += shfl_xor(x, off)
        float nv[32];
        for (int l = 0; l < 32; ++l) nv[l] = v[l] + v[l ^ off];
        std::memcpy(v, nv, sizeof v);
    }
    return v[0];
}
// lane reductions of the kernels as lane permutations: permlanex16 (partner l ^ 16), row_xmask:m (partner l ^ m within the row of 16)
float lane_reduce(float* v, const int* partners, int n) {
    for (int s = 0; s < n; ++s) {
        float nv[32];
        for (int l = 0; l < 32; ++l) nv[l] = v[l] + v[l ^ partners[s]];
        std::memcpy(v, nv, sizeof nv);
    }
    return v[0];
}
// STRATA_RDNA_Q3K=exact: wave32 lane loop.  `rp` = the row in the 110-byte (stride 110) or repacked (112) layout; hoist = scales from three words
float exact_model(const uint8_t* rp, int stride, bool hoist, const XBlk* x, int nsb) {
    float v[32];
    for (int lane = 0; lane < 32; ++lane) {
        const int p = lane >> 4, q = lane & 15, h = q >> 3, q8 = q & 7;
        float t[4] = {0.f, 0.f, 0.f, 0.f};
        for (int sb0 = p; sb0 < nsb; sb0 += 8)
            for (int g = 0; g < 4; ++g) {
                const int sb = sb0 + 2 * g;
                if (sb >= nsb) continue;
                const uint8_t* b = rp + (size_t) sb * stride;
                const uint32_t vl = ldw(b + 32 + 4 * q), hm = ldw(b + 4 * q8);
                int sc[4];
                for (int i = 0; i < 4; ++i)
                    sc[i] = hoist ? k::rq3k_scale_w(ldw(b + 96), ldw(b + 100), ldw(b + 104), k::rq3k_exact_isc(q, i))
                                  : k::rq3k_scale(b + 96, k::rq3k_exact_isc(q, i));
                const float d3 = h2f((uint16_t) (ldw(b + 108) & 0xffff));
                int dots[4];
                float d8[4];
                for (int i = 0; i < 4; ++i) {
                    const XBlk& xb = x[(size_t) sb * 8 + 4 * h + i];
                    uint32_t u; std::memcpy(&u, xb.qs + 4 * q8, 4);
                    dots[i] = dot4_bytes(k::rq3k_w4(vl, hm, 4 * h + i), u);
                    d8[i] = xb.d8;
                }
                t[g] += k::rq3k_exact_combine(dots, sc, d8, d3);
            }
        v[lane] = t[0]; v[lane] += t[1]; v[lane] += t[2]; v[lane] += t[3];
    }
    static const int kOrder[5] = {16, 8, 4, 2, 1};   // permlanex16, then row_xmask 8, 4, 2, 1
    return lane_reduce(v, kOrder, 5);
}
// fast order (STRATA_RDNA_Q3K=1): lane (j, l0) takes 8 values of group j of every block, fmaf accumulate, DPP-order reduction xor 1, 2, 4, 8, 16
float fast_model(const uint8_t* rp, int stride, bool hoist, const XBlk* x, int nsb) {
    float v[32];
    for (int lane = 0; lane < 32; ++lane) {
        const int j = lane >> 2, l0 = (lane & 3) * 8;
        float acc = 0.0f;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* b = rp + (size_t) sb * stride;
            const uint8_t* qp = b + 32 + 32 * (j >> 2) + l0;
            const uint8_t* hp = b + l0;
            const int w0 = (int) k::rq3k_w4(ldw(qp), ldw(hp), j), w1 = (int) k::rq3k_w4(ldw(qp + 4), ldw(hp + 4), j);
            const float d = h2f((uint16_t) (ldw(b + 108) & 0xffff));
            const int sc = hoist ? k::rq3k_scale_w(ldw(b + 96), ldw(b + 100), ldw(b + 104), 2 * j + (l0 >> 4)) : k::rq3k_scale(b + 96, 2 * j + (l0 >> 4));
            const XBlk& xb = x[(size_t) sb * 8 + j];
            uint32_t u0, u1; std::memcpy(&u0, xb.qs + l0, 4); std::memcpy(&u1, xb.qs + l0 + 4, 4);
            const int s1 = dot4_bytes(w0, u0) + dot4_bytes(w1, u1);
            acc = std::fmaf(xb.d8 * (d * (float) sc), (float) s1, acc);
        }
        v[lane] = acc;
    }
    static const int kOrder[5] = {1, 2, 4, 8, 16};
    return lane_reduce(v, kOrder, 5);
}
bool same(float a, float b) { uint32_t x, y; std::memcpy(&x, &a, 4); std::memcpy(&y, &b, 4); return x == y; }

}  // namespace

int part2_repack_hoist_exact() {
    uint64_t st = 0x2545F4914F6CDD1Dull;
    auto next = [&]() { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st; };
    long long cases = 0, bad_exact = 0, bad_rep = 0, bad_hoist = 0, bad_scale = 0, fast_differs = 0, bad_pad = 0;
    const int kNsb[] = {1, 2, 3, 7, 8, 9, 10, 16, 17, 20};
    for (int nsb : kNsb)
        for (int it = 0; it < 120; ++it) {
            std::vector<uint8_t> row((size_t) nsb * 110);
            for (auto& b : row) b = (uint8_t) (next() & 0xff);
            for (int sb = 0; sb < nsb; ++sb) {
                const uint64_t x = next();
                const uint16_t h = (uint16_t) ((((x >> 40) & 1) << 15) | ((5u + (x >> 8) % 8u) << 10) | (x & 0x3ffu));
                std::memcpy(row.data() + (size_t) sb * 110 + 108, &h, 2);
            }
            std::vector<uint8_t> rep((size_t) nsb * 112 + 16, 0xAA);   // pre-filled: the pad bytes must be written by the repack
            for (int sb = 0; sb < nsb; ++sb) k::rq3k_repack_block(row.data() + (size_t) sb * 110, rep.data() + (size_t) sb * 112);
            for (int sb = 0; sb < nsb; ++sb)
                bad_pad += rep[(size_t) sb * 112 + 110] != 0 || rep[(size_t) sb * 112 + 111] != 0 ||
                           std::memcmp(rep.data() + (size_t) sb * 112, row.data() + (size_t) sb * 110, 110) != 0;
            std::vector<XBlk> x((size_t) nsb * 8);
            for (auto& xb : x) {
                const uint64_t r = next();
                xb.d8 = h2f((uint16_t) ((((r >> 20) & 1) << 15) | ((8u + (r >> 8) % 6u) << 10) | (r & 0x3ffu)));
                for (auto& q : xb.qs) q = (int8_t) (next() & 0xff);
            }
            const float g = generic_model(row.data(), x.data(), nsb);
            const float e0 = exact_model(row.data(), 110, false, x.data(), nsb);
            ++cases;
            bad_exact += !same(g, e0);
            // repack and hoist change no bit (exact order, fast order)
            const float e1 = exact_model(rep.data(), 112, false, x.data(), nsb), e2 = exact_model(rep.data(), 112, true, x.data(), nsb),
                        e3 = exact_model(row.data(), 110, true, x.data(), nsb);
            bad_rep += !same(e0, e1);
            bad_hoist += !same(e0, e2) || !same(e0, e3);
            const float f0 = fast_model(row.data(), 110, false, x.data(), nsb), f1 = fast_model(rep.data(), 112, true, x.data(), nsb),
                        f2 = fast_model(rep.data(), 112, false, x.data(), nsb), f3 = fast_model(row.data(), 110, true, x.data(), nsb);
            bad_rep += !same(f0, f2);
            bad_hoist += !same(f0, f1) || !same(f0, f3);
            fast_differs += !same(f0, g);   // the control: the fast order is another sum
        }
    for (int i = 0; i < 16; ++i) {   // rq3k_scale_w against rq3k_scale on the bytes, all 16 scale indices of random scale fields
        for (int it = 0; it < 2000; ++it) {
            uint8_t sc12[16];
            for (auto& b : sc12) b = (uint8_t) (next() & 0xff);
            bad_scale += k::rq3k_scale_w(ldw(sc12), ldw(sc12 + 4), ldw(sc12 + 8), i) != k::rq3k_scale(sc12, i);
        }
    }
    const bool ok = bad_exact == 0 && bad_rep == 0 && bad_hoist == 0 && bad_scale == 0 && bad_pad == 0 && fast_differs > 0;
    std::printf("rdna_q3k_decode_test part 2: %lld random rows (nsb 1..20): exact model vs generic model %lld bit differences; repack %lld, hoist %lld, scale_w %lld,"
                " repack pad/copy %lld; control: the fast order differs from the generic in %lld rows (must be > 0) -> %s\n",
                cases, bad_exact, bad_rep, bad_hoist, bad_scale, bad_pad, fast_differs, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
