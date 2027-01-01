// src/inkling2/hip/ink_hip_decfuse_rules.h - the host side of STRATA_INK_DEC_FUSE: the bit set, which weight row a block of the fused QKV
// projection computes, and the counters of the kernels whose last block merges.  No GPU: tests/core/ink_hip_decfuse_test.cpp checks it.
// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

namespace strata::inkling2::decfuse {

// STRATA_INK_DEC_FUSE: fewer kernel launches for a decode step of one token, a bit set (31 = all).
// Default 0 = the shipped path, byte for byte.  Every bit keeps the arithmetic order of every reduction of the kernels it replaces (see ink_hip_decfuse.hip.h).
//   1  kFuseQkv         one launch for the QKV projection of the visits whose Q, K and V inputs differ (global visits and visits with loop messages):
//                       qrg + sink + k + v (+ the two ShortConv weight projections of a global visit) -> k_bf16_gemv1_qkvrg_mi          (-72 launches per token)
//   2  kFuseKvSconv     ShortConv of K and V folded into the K/V head blocks of the Q/R/K/V norm + KV store + rel-pos kernel               (-48)
//   4  kFuseAttn        split-KV decode attention part + reduce in one kernel (the last block of a head merges the 4 partials)           (-48)
//   8  kFuseRouter      router gemv + top-8 + the f16 copy of the MLP input in one kernel (the last block of a row does the top-8)        (-48)
//   16 kFuseRouterMix   the pre-MLP AttnRes mix + RMSNorm of a visit without loop messages is recomputed inside the router blocks         (-24)
inline constexpr unsigned kFuseQkv = 1u, kFuseKvSconv = 2u, kFuseAttn = 4u, kFuseRouter = 8u, kFuseRouterMix = 16u, kFuseAll = 31u;

// "0".."31" (decimal digits only) is the bit set; unset, empty, text, a sign, a value above 31 or a leading-garbage string is 0 (off).
inline unsigned dec_fuse_parse(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return 0u;
    unsigned n = 0;
    for (const char* p = v; *p; ++p) {
        if (*p < '0' || *p > '9') return 0u;
        n = n * 10u + static_cast<unsigned>(*p - '0');
        if (n > kFuseAll) return 0u;
    }
    return n;
}

// Tickets per launch family (device counters, zero between launches: the last block resets its own counter).  Attention: m * n_head + head
// (m < kFuseMaxRows); router: kFuseMaxRows * n_head + m.
inline constexpr int kFuseMaxRows = 64;
constexpr int fuse_attn_ticket(int m, int head, int n_head) noexcept { return m * n_head + head; }
constexpr int fuse_router_ticket(int m, int n_head) noexcept { return kFuseMaxRows * n_head + m; }
constexpr int fuse_ticket_count(int n_head) noexcept { return kFuseMaxRows * (n_head + 1); }
constexpr bool fuse_is_last(int ticket, int n_arrivals) noexcept { return ticket == n_arrivals - 1; }

// Multi-input QKV gemv: the rows of the concatenated weight [q | r | gate | k | v] followed by the n_sink sink rows; a block is 8 waves = 8 rows.
// Which activation a block reads follows from its first row, so every segment boundary must be a multiple of 8 (qkv_layout_ok).
enum QkvSeg : int { kSegQ = 0, kSegR = 1, kSegG = 2, kSegK = 3, kSegV = 4, kSegSink = 5 };
struct QkvRow { int seg; int idx; };   // idx: the index in the output array of the segment (sink: the sink index)
constexpr QkvRow qkv_row_map(int row, int q_dim, int r_dim, int kv_dim) noexcept {
    return row < q_dim                      ? QkvRow{kSegQ, row}
         : row < q_dim + r_dim              ? QkvRow{kSegR, row - q_dim}
         : row < 2 * q_dim + r_dim          ? QkvRow{kSegG, row - q_dim - r_dim}
         : row < 2 * q_dim + r_dim + kv_dim ? QkvRow{kSegK, row - (2 * q_dim + r_dim)}
         : row < 2 * q_dim + r_dim + 2 * kv_dim ? QkvRow{kSegV, row - (2 * q_dim + r_dim + kv_dim)}
                                            : QkvRow{kSegSink, row - (2 * q_dim + r_dim + 2 * kv_dim)};
}
// Activation selector of a block (0 = Q input, 1 = K input, 2 = V input); the sink rows read the Q input (the shipped k_bf16_gemv1_qkvrg does).
constexpr int qkv_block_input(int block, int q_dim, int r_dim, int kv_dim) noexcept {
    const QkvRow r = qkv_row_map(block * 8, q_dim, r_dim, kv_dim);
    return r.seg == kSegK ? 1 : (r.seg == kSegV ? 2 : 0);
}
constexpr int qkv_gemv_blocks(int q_dim, int r_dim, int kv_dim, int n_sink) noexcept { return (2 * q_dim + r_dim + 2 * kv_dim + n_sink + 7) / 8; }
// Every segment starts on a block boundary: a block never mixes two activations.
constexpr bool qkv_layout_ok(int q_dim, int r_dim, int kv_dim) noexcept {
    return (q_dim & 7) == 0 && (r_dim & 7) == 0 && (kv_dim & 7) == 0;
}

}  // namespace strata::inkling2::decfuse
