// include/strata/kernels/cpu/pool_spin.hpp - STRATA_POOL_ADAPTIVE_SPIN (LEADS.md Part Z Z5; the idea of Juud_engine's JUUD_POOL_ADAPTIVE_SPIN as Xolotl (MIT) ported it; own code, off by
// default).  A pool worker that has just finished a batch which ENDS the CPU's work for a layer (a whole expert, or a down phase: modes 0, 2, 4, 6) parks after a short spin instead of
// the 20 ms kSpinBeforeSleep; after a gate/up phase (it is followed by its down phase at once) it keeps the normal spin.  The jobs and their bits are unchanged.  An explicit
// STRATA_POOL_SPIN_US wins.  Header-only, no GPU: src/kernels/cpu/pool_spin_test.cpp.
#pragma once

#include <chrono>

namespace strata::kernels::cpu {

/// "1" = on; unset, empty or anything else = off.
inline bool pool_adaptive_spin_parse(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }

/// A batch of this pool mode ends the CPU's work for a layer: a whole expert (0), a down row phase (2, 4 native multi, 6 native).
inline bool pool_final_phase(int mode) { return mode == 0 || mode == 2 || mode == 4 || mode == 6; }

/// The spin before a worker sleeps, after a batch of `mode`: `final_spin` when adaptive and the batch was a final phase, else `normal`.
inline std::chrono::microseconds pool_park_spin(bool adaptive, int mode, std::chrono::microseconds normal, std::chrono::microseconds final_spin) {
    return adaptive && pool_final_phase(mode) ? final_spin : normal;
}

}  // namespace strata::kernels::cpu
