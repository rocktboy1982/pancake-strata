// pool_spin_test: the rule of STRATA_POOL_ADAPTIVE_SPIN (include/strata/kernels/cpu/pool_spin.hpp).  No GPU.
#include <chrono>
#include <cstdio>

#include "strata/kernels/cpu/pool_spin.hpp"

using namespace strata::kernels::cpu;
using us = std::chrono::microseconds;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    CHECK(!pool_adaptive_spin_parse(nullptr) && !pool_adaptive_spin_parse("") && !pool_adaptive_spin_parse("0") && !pool_adaptive_spin_parse("11") && pool_adaptive_spin_parse("1"));
    const us normal(20000), fin(100);
    for (int mode = 0; mode <= 9; ++mode) {
        const bool final_phase = mode == 0 || mode == 2 || mode == 4 || mode == 6;
        CHECK(pool_final_phase(mode) == final_phase);
        CHECK(pool_park_spin(false, mode, normal, fin) == normal);                          // off: never a change
        CHECK(pool_park_spin(true, mode, normal, fin) == (final_phase ? fin : normal));    // on: the short spin only after a final phase
    }
    if (failed) { std::fprintf(stderr, "pool_spin_test: %d failure(s)\n", failed); return 1; }
    std::printf("pool_spin_test: ok\n");
    return 0;
}
