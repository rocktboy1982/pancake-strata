// Host test of STRATA_RDNA_UNR's table (include/strata/kernels/rdna_unr.hpp, used by rdna_mmvq.cu): the default counts are the ones the kernels had
// (the verbatim old template-default expressions, every format and column count), the switch accepts 1 / 2 / 4 / 8 only, applies to launches of up to 8
// columns (8 with 7 or 8 columns is 4: the instances that spilled are not built), and leaves the default everywhere else.  NOT a GPU test: the byte parity of the kernels is ctest rdna_unr_parity.
#include "strata/kernels/rdna_unr.hpp"

#include <cstdio>

namespace k = strata::kernels;
static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

// the expressions before the switch: rdna_q6k_kernel `UNR = (NC <= 2 ? 5 : NC <= 4 ? 3 : NC <= 8 ? 2 : 1)`, rdna_kq_kernel `UNR = (FMT == 21 ? 2 : (NC <= 2 ? 5 : ...))`
static constexpr int old_q6k(int nc) { return nc <= 2 ? 5 : nc <= 4 ? 3 : nc <= 8 ? 2 : 1; }
static constexpr int old_kq(int fmt, int nc) { return fmt == 21 ? 2 : (nc <= 2 ? 5 : nc <= 4 ? 3 : nc <= 8 ? 2 : 1); }

int main() {
    const int kq[] = {12, 13, 21, 23};
    int n = 0;
    for (int nc = 1; nc <= 16; ++nc) {
        CHECK(k::rdna_unr_default(14, nc) == old_q6k(nc));
        for (int f : kq) {
            CHECK(k::rdna_unr_default(f, nc) == old_kq(f, nc));
            CHECK(k::rdna_unr_pick(f, nc, 0) == old_kq(f, nc));   // off: the old count
            for (int ovr = -2; ovr <= 9; ++ovr) {
                const bool ok = ovr == 1 || ovr == 2 || ovr == 4 || ovr == 8;
                CHECK(k::rdna_unr_valid(ovr) == ok);
                CHECK(k::rdna_unr_pick(f, nc, ovr) == (ok && nc <= 8 ? (ovr == 8 && nc >= 7 ? 4 : ovr) : old_kq(f, nc)));   // 8 with 7 / 8 columns spills: 4
                ++n;
            }
        }
    }
    std::printf("rdna_unr_pick: %d cases, %s\n", n, g_fail ? "FAILED" : "default table = the old counts, the switch only picks 1/2/4/8 for up to 8 columns");
    return g_fail ? 1 : 0;
}
