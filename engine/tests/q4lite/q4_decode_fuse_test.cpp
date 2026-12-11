// q4_decode_fuse_test: the gate of STRATA_DECODE_FUSE_INJECT_NORM (src/q4lite/q4_decode_fuse.hpp).  No GPU.
// Off unless the variable is set to something other than "" / "0"; on, the fused launch is used only in the single-token decode graph body.
#include "q4_decode_fuse.hpp"

#include <cstdio>

using namespace strata::q4lite;

static int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_bad; } } while (0)

int main() {
    // the text of the switch
    CHECK(!decode_fuse_inject_norm_text(nullptr));
    CHECK(!decode_fuse_inject_norm_text(""));
    CHECK(!decode_fuse_inject_norm_text("0"));
    CHECK(!decode_fuse_inject_norm_text("0abc"));
    CHECK(decode_fuse_inject_norm_text("1"));
    CHECK(decode_fuse_inject_norm_text("on"));
    CHECK(decode_fuse_inject_norm_text("2"));
    // the gate: env_on, N, batch, seg, capture, profile, loop
    CHECK(decode_fuse_inject_norm_gate(true, 1, false, false, false, false, false));
    CHECK(!decode_fuse_inject_norm_gate(false, 1, false, false, false, false, false));   // off: the old launch sequence
    CHECK(!decode_fuse_inject_norm_gate(true, 2, false, false, false, false, false));    // verify windows, prefill chunks
    CHECK(!decode_fuse_inject_norm_gate(true, 16, false, false, false, false, false));
    CHECK(!decode_fuse_inject_norm_gate(true, 1, true, false, false, false, false));     // batched decode
    CHECK(!decode_fuse_inject_norm_gate(true, 1, false, true, false, false, false));     // segments
    CHECK(!decode_fuse_inject_norm_gate(true, 1, false, false, true, false, false));     // capture of the intermediate states
    CHECK(!decode_fuse_inject_norm_gate(true, 1, false, false, false, true, false));     // the per-section profile
    CHECK(!decode_fuse_inject_norm_gate(true, 1, false, false, false, false, true));     // the Loop
    // every other combination with env off is off
    for (int m = 0; m < 32; ++m)
        CHECK(!decode_fuse_inject_norm_gate(false, (m & 1) ? 1 : 3, (m & 2) != 0, (m & 4) != 0, (m & 8) != 0, (m & 16) != 0, false));
    if (g_bad == 0) std::printf("q4_decode_fuse_test: ok\n");
    return g_bad == 0 ? 0 : 1;
}
