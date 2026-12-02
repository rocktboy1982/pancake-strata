// include/strata/kernels/cpu/iq3s_q4.hpp - STRATA_CPU_Q4REPACK=<GiB> (code lead I, default off): a Q4-like side copy of the HOT CPU-resident IQ3_S experts' gate/up rows.
//
// IQ3_S weights are exactly sign * (odd 1..15) per element, so every weight is a 4-bit code c = (v + 15) / 2 and the integer dot product of a repacked row is the
// IQ3_S one: the CPU decode (grid lookups, sign expansion) that bounds a one-token IQ3_S expert becomes a nibble unpack.  Layout "A", 136 bytes per 256 values:
// [0,128) nibbles (byte p of 32-byte group j: low nibble = value 64j + p, high nibble = value 64j + 32 + p), [128,130) the f16 block scale d, [130,134) the four
// scale bytes of block_iq3_s (two 4-bit scales each), [134,136) zero.  A repacked expert is [gate rows | up rows] (the down rows stay in the original blob).
//
// The kernel's int32 lanes are the IQ3_S kernel's lane for lane (iq3s_q4_parity), so the float result is the same bit for bit in both float orders the engine uses
// (the multi-token order of iq256_gu_rows and the ggml-cpu single-token order that a lone token takes where STRATA_IQ_MT_MIN is not 1).  The side copy is an
// ADDITION to the expert's blob (the blob stays the source of truth and the fallback): it takes RAM, budgeted by the switch.
#pragma once

#include <cstddef>
#include <cstdint>

#include "strata/kernels/cpu/native_expert.hpp"

namespace strata::kernels::cpu {

inline constexpr size_t kIq3sQ4Block = 136;   ///< bytes per 256 values
inline constexpr int kIq3sQ4MaxTokens = 4;    ///< above this the original kernel is as fast or faster (the PC microbench: 6 tokens 0.9-1.2x)

/// STRATA_CPU_Q4REPACK: the budget in GiB (0 / unset / unparsable: off).  The side copies never take RAM below a 4 GiB reserve of MemAvailable.
double iq3s_q4_budget_gib() noexcept;
/// The switch is on and this CPU runs the AVX-2 kernel (AVX2, no AVX-512, STRATA_NO_IQ256 not set).
bool iq3s_q4_enabled() noexcept;

/// Type 21 gate/up, n_embd a multiple of 256, no tail.
bool iq3s_q4_fmt_ok(const NativeFmt& f) noexcept;
size_t iq3s_q4_row_bytes(int64_t n_embd) noexcept;
/// Bytes of one repacked expert (gate + up): 2 * n_ff * row.
size_t iq3s_q4_gu_bytes(const NativeFmt& f) noexcept;
/// blob = the original [gate | up | down] expert (rows gu_row apart, up at f.up_off); dst = iq3s_q4_gu_bytes(f) bytes.
void iq3s_q4_repack_gu(const NativeFmt& f, const uint8_t* blob, uint8_t* dst) noexcept;
/// ff[t][r] = silu(gate_r . a[t]) * (up_r . a[t]) over the repacked expert `q4`, rows [r0, r1), nt in 1..kIq3sQ4MaxTokens, Q8_K activations.
/// ggml_order: the float order of ggml-cpu's single-token dot (a lone token); else the multi-token kernel's (iq256_gu_rows).
void iq3s_q4_gu_rows(bool ggml_order, const NativeFmt& f, const uint8_t* q4, const void* const* act, int nt, float* const* ff, int r0, int r1);
/// The engine's dispatch for a job with a repacked expert: the rows if this CPU / arithmetic / token count take them (and the bits are the ones native_gu_rows
/// gives), false when the caller must run native_gu_rows on the original blob.
bool native_gu_rows_q4(const NativeFmt& f, const uint8_t* q4, const void* const* act, int nt, float* const* ff, int r0, int r1, NativeArithmetic arith);

// ---- the hot subset (a process-wide store; thread-safe; the decode thread is the one that notes, looks up and refreshes)
/// A CPU evaluation of expert `key` (= layer * n_expert + expert) whose original blob is at `src`: counts it, and from the second one asks the background thread to
/// repack it when a slot is free.  Every call is also the safe point at which the slots of invalidated experts return to the free list.
void iq3s_q4_note(uint64_t key, const NativeFmt& f, const uint8_t* src);
/// The repacked rows of `key` when they were made from the bytes now at `src` (nullptr: none, still being made, or the blob moved).
const uint8_t* iq3s_q4_lookup(uint64_t key, const uint8_t* src);
/// The expert's bytes move or are replaced (a tier swap): its repack is dropped (the slot is reused at the next safe point, never under a running job).
void iq3s_q4_invalidate(uint64_t key) noexcept;

/// bookkeeping of one range call of the repacked rows (the dispatch in native_expert.cpp calls it)
void iq3s_q4_count(int nt, uint64_t blocks, bool ggml_order) noexcept;

struct Iq3sQ4Counters {
    uint64_t calls[kIq3sQ4MaxTokens + 1] = {};   ///< range calls of the repacked kernel by token count
    uint64_t blocks = 0, token_blocks = 0, ggml_calls = 0;
    uint64_t notes = 0, hits = 0, repacks = 0, repack_us = 0, invalidations = 0, evictions = 0, refused = 0;
    uint64_t slots_total = 0, slots_ready = 0, slot_bytes = 0;
};
Iq3sQ4Counters iq3s_q4_counters() noexcept;
/// "STRATA_CPU_Q4REPACK=G: this request: ..." for the work since `from`, or "" (return 0) when the kernel did nothing.
int iq3s_q4_line(char* buf, size_t cap, const Iq3sQ4Counters& from) noexcept;

}  // namespace strata::kernels::cpu
