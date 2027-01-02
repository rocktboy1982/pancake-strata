// STRATA_INK_GFX11_FAST and STRATA_INK_FAST_<NAME>: which parts of the fast set the switches select (src/inkling2/hip/ink_hip_fast_rules.h). No GPU.
#include <cstdio>
#include <initializer_list>

#include "ink_hip_fast_rules.h"

using namespace strata::inkling2::fastset;

static int fails = 0;
static void chk(bool ok, const char* what) {
    if (!ok) { ++fails; std::printf("FAIL: %s\n", what); }
}

int main() {
    chk(fast_bits(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr) == kAll, "nothing set: all five (the default since v0.2.49)");
    chk(fast_bits("", nullptr, nullptr, nullptr, nullptr, nullptr) == kAll, "an empty bundle is unset");
    chk(fast_bits("0", nullptr, nullptr, nullptr, nullptr, nullptr) == 0u, "the bundle at 0: off");
    chk(fast_bits(nullptr, "0", "0", "0", "0", "0") == kAll, "a part at 0 asks for nothing");
    chk(!fast_asked(nullptr, nullptr, "0", nullptr, nullptr, nullptr) && !fast_asked("0", nullptr, nullptr, nullptr, nullptr, nullptr), "the default was not asked for");
    chk(fast_asked("1", nullptr, nullptr, nullptr, nullptr, nullptr) && fast_asked(nullptr, nullptr, nullptr, nullptr, nullptr, "1"), "the bundle or a part was");
    chk(fast_bits("1", nullptr, nullptr, nullptr, nullptr, nullptr) == kAll, "the bundle is all five");
    chk(fast_bits("1", "1", "0", nullptr, nullptr, nullptr) == kAll, "the bundle wins over a part");
    chk(fast_bits("0", "1", nullptr, nullptr, nullptr, nullptr) == kChunk, "chunk");
    chk(fast_bits(nullptr, nullptr, "1", nullptr, nullptr, nullptr) == kAttnSwa, "swa");
    chk(fast_bits(nullptr, nullptr, nullptr, "1", nullptr, nullptr) == kAttnGlobal, "global");
    chk(fast_bits(nullptr, nullptr, nullptr, nullptr, "1", nullptr) == kLoopCtrl, "loop controllers");
    chk(fast_bits(nullptr, nullptr, nullptr, nullptr, nullptr, "1") == kFlush, "flush");
    chk(fast_bits(nullptr, "1", "1", "1", "1", "1") == kAll, "five parts are the bundle");
    chk(fast_bits("0", "", "10", "0", " 1", "on") == 0u, "only \"1\" is on");
    chk(fast_bits_exact(0u) && fast_bits_exact(kFlush), "the flush alone keeps the bits");
    for (unsigned b : {kChunk, kAttnSwa, kAttnGlobal, kLoopCtrl}) chk(!fast_bits_exact(b | kFlush), "every other part does not");
    std::printf(fails == 0 ? "ink_hip_fast_rules_test: OK\n" : "ink_hip_fast_rules_test: %d FAILED\n", fails);
    return fails == 0 ? 0 : 1;
}
