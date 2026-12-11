// src/q4lite/q4_decode_fuse.hpp - STRATA_DECODE_FUSE_INJECT_NORM: the gate of the decode launch fusion "hc_inject folded into the next hc_norm_rot" (header only, host-testable).
//
// In a decode layer the attention / GDN mixer output y is added to the residual state h by hc_inject (grid (D/256, N), one launch), and the next kernel, k_hc_norm_rot of the MLP
// hyper-connection read, reads h again.  k_hc_inject_norm_rot (q4_hc.cu) does both in one launch.  Exact (E0): the same per-element float operations in the same thread order.
// Off by default: with the variable unset nothing in the old launch sequence changes.
#pragma once

#include <cstdlib>

namespace strata::q4lite {

// the text of the switch: set and not "0" / empty = on
inline bool decode_fuse_inject_norm_text(const char* e) { return e != nullptr && e[0] != 0 && e[0] != '0'; }

inline bool decode_fuse_inject_norm_env() {
    static const bool on = decode_fuse_inject_norm_text(std::getenv("STRATA_DECODE_FUSE_INJECT_NORM"));
    return on;
}

// the engine-side gate: the fused launch replaces hc_inject + the MLP hc read only in the single-token decode graph body (one sequence, no capture / profile / batched / segment / Loop run)
inline bool decode_fuse_inject_norm_gate(bool env_on, int N, bool batch, bool seg, bool capture, bool profile, bool loop) {
    return env_on && N == 1 && !batch && !seg && !capture && !profile && !loop;
}

}  // namespace strata::q4lite
