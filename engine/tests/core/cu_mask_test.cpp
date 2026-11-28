// cu_mask_test: the host arithmetic of STRATA_AUX_CU_RESERVE / STRATA_AUX_CU_MASK (LEADS.md Part T T17), no GPU.
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "strata/core/cu_mask.hpp"

#ifdef _WIN32
static void setenv(const char* k, const char* v, int) { _putenv_s(k, v); }
#endif

using namespace strata::core::cu_mask;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
    // default off: nothing set in this process
    CHECK(reserve_env() == 0 && aux_mask_env().empty());
    std::vector<uint32_t> m;
    CHECK(parse_hex("f", m) && m.size() == 1 && m[0] == 0xFu);
    CHECK(parse_hex("0xFF00", m) && m.size() == 1 && m[0] == 0xFF00u);
    CHECK(parse_hex("1ffffffff", m) && m.size() == 2 && m[0] == 0xFFFFFFFFu && m[1] == 1u);   // 33 CUs, little-endian words
    CHECK(parse_hex("00000001ffffffffa", m) && m.size() == 3 && m[0] == 0xFFFFFFFAu);
    CHECK(!parse_hex("", m) && m.empty());
    CHECK(!parse_hex(nullptr, m));
    CHECK(!parse_hex("0", m) && !parse_hex("0x00", m));        // no CU at all
    CHECK(!parse_hex("12g4", m) && m.empty());                 // a bad character leaves nothing behind
    // main mask: all CUs but the lowest n
    CHECK(main_mask(84, 0).empty() && main_mask(1, 4).empty() && main_mask(84, -3).empty());
    for (int total : {2, 31, 32, 33, 64, 84, 96, 128}) {
        for (int r : {1, 2, 4, 8, 16, total - 1, total, total + 9}) {
            const std::vector<uint32_t> mm = main_mask(total, r);
            if (total <= 1) continue;
            const int want_res = r > total - 1 ? total - 1 : r;
            CHECK(popcount(mm) == total - want_res);
            CHECK(mm.size() == (size_t) (total + 31) / 32);
            for (int cu = 0; cu < (int) mm.size() * 32; ++cu) {
                const bool set = (mm[(size_t) cu / 32] >> (cu % 32)) & 1u;
                CHECK(set == (cu >= want_res && cu < total));
            }
        }
    }
    // 7900 XT: 84 CUs, reserve 4 -> 80 set bits, bit 4 is the first
    const std::vector<uint32_t> mm = main_mask(84, 4);
    CHECK(mm.size() == 3 && mm[0] == 0xFFFFFFF0u && mm[1] == 0xFFFFFFFFu && mm[2] == 0xFFFFFu);
    // the env readers
    setenv("STRATA_AUX_CU_RESERVE", "4", 1);
    CHECK(reserve_env() == 4);
    setenv("STRATA_AUX_CU_RESERVE", "-2", 1);
    CHECK(reserve_env() == 0);
    setenv("STRATA_AUX_CU_RESERVE", "x", 1);
    CHECK(reserve_env() == 0);
    setenv("STRATA_AUX_CU_MASK", "0xF", 1);
    CHECK(aux_mask_env().size() == 1 && aux_mask_env()[0] == 0xFu);
    setenv("STRATA_AUX_CU_MASK", "zz", 1);
    CHECK(aux_mask_env().empty());
    if (fails == 0) std::printf("cu_mask_test: PASS\n");
    return fails == 0 ? 0 : 1;
}
