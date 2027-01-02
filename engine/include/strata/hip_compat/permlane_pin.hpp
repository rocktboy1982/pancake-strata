// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// ROCm 6.3 to 7.1.1: keep v_permlane16 / v_permlanex16 where the source puts them.
//
// The compilers of these versions do not mark the two instructions as convergent (fixed in LLVM by
// llvm/llvm-project#142962, in ROCm from 7.2).  When only `if (lane == 0)` uses the result of a wave32 sum, the backend
// moves the last exchange into that branch.  Lane 16 is switched off there, so lane 0 gets nothing from lanes 16-31 and
// the sum misses half of the wave.  An empty volatile asm that reads the result in place forbids the move and adds no
// instruction.  Checked on a probe compiled for gfx1100, gfx1030 and gfx1201: 6.3.4, 6.4.4, 7.0, 7.0.2, 7.1 and 7.1.1
// move it; 6.2.4, 7.2 and 7.2.4 do not, and for them this file is empty.
#pragma once
#include <hip/hip_version.h>
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang_major__) && __clang_major__ < 21 && \
    (HIP_VERSION_MAJOR == 7 || (HIP_VERSION_MAJOR == 6 && HIP_VERSION_MINOR >= 3))
namespace strata::hip_compat {
template <typename V>
__attribute__((device, always_inline)) inline V permlane_pin(V v) {
    static_assert(sizeof(V) == 4, "one 32-bit register");
    __asm__ volatile("" : "+v"(v));
    return v;
}
}  // namespace strata::hip_compat
// (a macro's own name is not expanded again inside its expansion: these call the builtins)
#define __builtin_amdgcn_permlane16(...) (::strata::hip_compat::permlane_pin(__builtin_amdgcn_permlane16(__VA_ARGS__)))
#define __builtin_amdgcn_permlanex16(...) (::strata::hip_compat::permlane_pin(__builtin_amdgcn_permlanex16(__VA_ARGS__)))
#endif
