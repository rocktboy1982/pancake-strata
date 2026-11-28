// include/strata/kernels/sampler_f32.hpp - STRATA_SAMPLER_F32=1 and STRATA_ROUTER_F32=1 (default OFF; LEADS.md Part U, lead U2, follow-up U2b, owner order
// 2026-11-21): f32 CLONES of the f64 device kernels of the sampled tail (src/kernels/cuda/sampler.cu) and of the MoE router
// (src/kernels/cuda/router_top10.cu).  The f64 kernels stay as they are; the clone is a template instantiation `F32 = true` of the same source (the
// sampler: `F32 = false` is the old code, proven identical in ISA, TEST_LEDGER.md T-1110) or a NEW kernel (the router).
//
// SAMPLER (STRATA_SAMPLER_F32=1): the top_k selection has no f64 and is shared, so the candidate list, its order and its tie rule are the SAME code on both
// arms.  What changes is the tail over the (at most 64) kept logits: exp, the ordered sums, the quotients, the cumulative scans against top_p and against the
// Philox draw, and the Gumbel noise.  The sampled law is the same to about 2^-22 per cumulative boundary (tools/pancake/sampler_f32_model.py states the bound
// and measures it); a draw u that falls within that distance of a cut or of a cumulative boundary picks a neighbour, so bit-equality of the token is NOT
// claimed.  The greedy path (temperature 0) never reaches the clone: sample_tokens branches to the argmax before the tail.
//   Gumbel (STRATA_SPEC_GUMBEL=1): the same hash of (seed, counter, token id), its top 23 bits instead of 53 (z >> 41, +0.5, * 2^-23: exact in f32): the
//   noise is the f64 noise with u quantised to 2^-23 steps (law distortion about 2^-23).  The token agrees with the f64 arm unless two candidates' p / E are
//   within about 2^-22 relative or a very small u is drawn (tools/pancake/sampler_f32_model.py gumbel: measured, not bounded to zero).
// ROUTER (STRATA_ROUTER_F32=1): softmax in f32 (expf, ordered or tree f32 sum, 1/sum), the same top-k by p with ties to the lower index, the renormalisation
//   in f32.  p is an f32 expression of f32 operands; the f64 original rounds a double product to f32, so p can differ by an ulp or two and two experts whose
//   logits differ by a few ulp can swap ranks: the ids are not claimed equal.
// Both are LOSSY by class (KeyIfSet in conversation_disk_env.def) and need quality_gate.py / task_gate.py and the sampled-text distribution check before
// anything ships.  Wired strictly behind the switches: the default launches the f64 kernels only (counters below, tested).
#pragma once

#include <cmath>
#include <cstdlib>
#include <type_traits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_SF32_FN __host__ __device__ inline
#else
#define STRATA_SF32_FN inline
#endif

namespace strata::kernels::sf32 {

/// The arithmetic type of a tail instantiation: double (the original) or float.
template <bool F32>
using real_t = std::conditional_t<F32, float, double>;

/// `exp(a - b)` for logits a <= b.  F32 = false is, character for character, the original expression `exp((double) a - (double) b)`.
template <bool F32>
STRATA_SF32_FN real_t<F32> soft_exp(float a, float b) {
    if constexpr (F32) return expf(a - b);
    else return exp((double) a - (double) b);
}

/// A value starting with '1' turns the switch on (the same reading as STRATA_REDUCE_F32); read once, host side.
inline bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1';
}

}  // namespace strata::kernels::sf32

namespace strata::kernels {

/// Test hooks (host).  `mode`: -1 the environment (the default), 0 forced off, 1 forced on; lets one process run both arms.  The launch counters count the
/// launches of an f32 clone since the process started; the default path leaves them at 0.
void sampler_f32_test_force(int mode);
unsigned long long sampler_f32_launches();
void router_f32_test_force(int mode);
unsigned long long router_f32_launches();

}  // namespace strata::kernels
