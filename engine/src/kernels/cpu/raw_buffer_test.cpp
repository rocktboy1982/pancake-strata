// raw_buffer_test.cpp - host test of the descriptor packing in include/strata/kernels/raw_buffer.hpp (LEADS.md Part L L11).
// The device loads are the probe's job (tools/pancake/probes/raw_buffer.hip.cpp, box run); this checks the four words.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "strata/kernels/raw_buffer.hpp"

int main() {
    using namespace strata::kernels::rawbuf;
    int fail = 0;
    auto check = [&](bool c, const char* what) { if (!c) { std::printf("FAIL %s\n", what); ++fail; } };
    const Rsrc r = make_rsrc(0x00007f12'3456'7890ull, 1234567u);
    check(r.w[0] == 0x34567890u, "base low word");
    check(r.w[1] == 0x00007f12u, "base high word, stride 0 in bits 31:16");
    check(r.w[2] == 1234567u, "size in bytes");
    check(r.w[3] == kGfx11Word3, "flags word");
    const Rsrc big = make_rsrc(0xffff'ffff'ffff'ffffull, 4u, kGfx10Word3);   // bits above 47 never leak into the stride field
    check(big.w[1] == 0xffffu && big.w[0] == 0xffffffffu && big.w[3] == kGfx10Word3, "base bits above 47 are dropped");
    check(kAuxSlc == 2 && kAuxGlc == 1 && kAuxDlc == 4, "cache policy bits");
    // sub-dword reads (the RDNA GEMV kernels' byte / 16-bit fields): the dword at off & ~3 of a block, shifted, equals the byte / 16-bit value at off for
    // every offset of every block stride the kernels use (210 Q6_K, 144 Q4_K, 176 Q5_K, 136 IQ4_XS, 110 IQ3_S: blocks 2-byte aligned), and the dword never
    // leaves the row plus its 4 pad bytes (the descriptor size of WRd)
    std::mt19937 rng(7);
    for (int bb : {210, 144, 176, 136, 110}) {
        for (int nsb : {1, 3}) {
            std::vector<uint8_t> row((size_t) nsb * bb + 4, 0);
            for (size_t i = 0; i < (size_t) nsb * bb; ++i) row[i] = (uint8_t) rng();
            bool ok = true, inside = true;
            for (int sb = 0; sb < nsb; ++sb)
                for (int off = 0; off < bb; ++off) {
                    const int d0 = sb * bb + rb_dword_off(off);   // the dword's first byte: soffset + voffset
                    inside = inside && (size_t) d0 + 4 <= row.size();
                    uint32_t dw;
                    std::memcpy(&dw, row.data() + d0, 4);   // little endian host
                    ok = ok && rb_byte_of(dw, off) == row[(size_t) sb * bb + off];
                    if ((off & 1) == 0 && off + 1 < bb) {
                        uint16_t h;
                        std::memcpy(&h, row.data() + (size_t) sb * bb + off, 2);
                        ok = ok && rb_u16_of(dw, off) == h;
                    }
                }
            check(ok, "sub-dword field read equals the byte / 16-bit value");
            check(inside, "the dword stays inside the row plus 4 pad bytes");
        }
    }
    if (fail) return 1;
    std::printf("raw_buffer_test: PASS\n");
    return 0;
}
