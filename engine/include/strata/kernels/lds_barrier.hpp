// include/strata/kernels/lds_barrier.hpp - LEADS.md Part P lead L6 (hipfire attention_verify_wmma.gfx1100.hip VW_BAR, Apache-2.0;
// idea only, our own code, ported by hand from 2d0d03da4 / 4e160082a): the LDS-only workgroup barrier.
//
// pa_lds_only_barrier() is `s_waitcnt lgkmcnt(0); s_barrier` between two scheduling fences on a gfx11 target, and __syncthreads()
// on every other target.  __syncthreads() on gfx11 also waits the store counter (vscnt) and the global-memory release of the
// workgroup fence, so a register prefetch of the next tile that is still in flight serialises on it; the LDS-only form lets it
// stay in flight.
//
// VALID ONLY where the barrier orders LDS and no wave reads, after the barrier, a GLOBAL write another wave made before it (the
// global release the plain barrier gives is gone).  Audited use: the two barriers inside the chunk loop of
// prompt_attn_wmma_body (qsa_prompt_attn.cu): the data that crosses them goes through __shared__ (part, p, alpha, lsum, mrow,
// valid, vs, v), the only global stores of the kernel come after the loop.  Every other barrier keeps __syncthreads().
// Exactness: scheduling only (E0, bitwise).  The build has no macro: the call is made from a template instantiation that the
// host picks with STRATA_LDS_ONLY_BARRIER=1 (read once in qsa_prompt_attn.cu), so the default instantiations are unchanged.
#pragma once

#if defined(__HIPCC__)
namespace strata::kernels {
__device__ __forceinline__ void pa_lds_only_barrier() {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || \
    defined(__gfx1151__)
    __builtin_amdgcn_sched_barrier(0);
    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
#else
    __syncthreads();
#endif
}
}  // namespace strata::kernels
#endif
