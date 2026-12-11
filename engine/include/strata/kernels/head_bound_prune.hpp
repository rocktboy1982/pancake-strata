// include/strata/kernels/head_bound_prune.hpp - STRATA_HEAD_BOUND_PRUNE: the exact two-stage residual-norm LM head for HIP (RDNA3, wave32), default off.
//
// What it does: the verify window's greedy pick over the vocabulary (248,320 rows x 2,560 for the Qwen4 Q6_K head) normally reads the whole Q6_K head
// (521 MB) for every window.  With the switch on, a 4-bit PLANE copy of the head (about 346 MiB of extra VRAM at that shape) is read first (stage 1:
// about 70 % of the head's bytes), which gives each row an approximate logit and a rigorous slack from the per-superblock residual norms; every row whose
// upper bound is below a lower bound of the best logit is pruned, and the few that survive are evaluated with the head's own Q6_K arithmetic (stage 2).
// The token and its logit are bitwise the unpruned head's.  Design, exactness argument and the bound rule: head_bound_prune_rule.hpp.
//
// It plugs into the same slot as upstream's CUDA-only vhead_bitplane: the verify window writes the token ids straight into m_out_ and the full logits
// are materialised on demand from head_mixed_ (Verifier::ensure_head_logits), so nothing downstream changes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::kernels {

struct HeadPruneHandle;

/// STRATA_HEAD_BOUND_PRUNE=1 (read once; unset or anything else: off).
bool head_prune_requested();

/// Can the build and the device run it for this head: a HIP wave32 (gfx11) build, ggml type 14 (Q6_K), and a Q6_K decode path whose arithmetic the pruned head
/// reproduces bitwise: the RDNA kernel (STRATA_RDNA_Q6K / STRATA_HIP_FAST_DEC) or the packed / generic exact layout (STRATA_Q6_PACKED, the default of the
/// gfx11 product recipe).  `weights` is the GGUF-layout Q6_K matrix (the packed copy, if any, is registered under it).  False with the reason in `why`.
bool head_prune_supported(int ggml_type, const void* weights, int n_in, int n_out, std::string& why);

/// Device bytes the handle will hold for an [n_out x n_in] head: the plane, the scales, the norms and the per-window scratch.
size_t head_prune_bytes_needed(int n_in, int n_out);

/// Builds the plane from the device Q6_K matrix `d_weights` ([n_out] rows of n_in / 256 blocks of 210 bytes).  nullptr with the reason in `why` when it
/// cannot (allocation failed, unsupported shape): never throws, never leaves a partial allocation.
HeadPruneHandle* head_prune_create(int ggml_type, const void* d_weights, int n_in, int n_out, std::string& why);
void head_prune_destroy(HeadPruneHandle* h);   ///< safe on nullptr; prints the totals once if the switch ran
size_t head_prune_bytes(const HeadPruneHandle* h);
/// The arithmetic stage 2 reproduces: 1 = rdna_q6k_kernel, 2 = native_q6_k_packed_kernel (packed or generic exact layout); 0 for nullptr.
int head_prune_mode(const HeadPruneHandle* h);

/// Exact greedy argmax over all rows for `T` (1..16) columns of q8_1 blocks (`x_q8_1`: T contiguous columns of n_in / 32 blocks of 36 bytes, as
/// native_quantize_q8_1 writes them).  Writes the winning row of each column to out_tokens[0..T-1] (lowest row on a tie, NaN / -inf never win, token 0
/// when no row can win: argmax_rows' rule).  When `out_nonfinite` is not null, out_nonfinite[t * stride] is non-zero for a column whose activation,
/// a bound or a winning logit is not finite (the other entries of the column's stride are 0).  Only launches (graph-capture safe: no sync, no
/// allocation).  False if a launch failed.
bool head_prune_argmax(HeadPruneHandle* h, const void* x_q8_1, int T, int32_t* out_tokens, void* stream, uint32_t* out_nonfinite = nullptr,
                       int nonfinite_stride = 0);

/// Called once per window after the window's stream sync: every 128th call prints one log line with the pruned-row fraction and the survivor count
/// per column over the windows since the last line.
void head_prune_tick(HeadPruneHandle* h);

/// Test hook: the winning logit of each of the last call's `T` columns (the head's own float logit of the winning row), copied to the host (syncs).
bool head_prune_last_values(HeadPruneHandle* h, int T, float* out_values);

/// Test hook: totals since create {slices, columns, survivors before the seed row, survivors after it, max survivors of a column, non-finite columns}.
bool head_prune_stats(HeadPruneHandle* h, unsigned long long out[6]);

}  // namespace strata::kernels
