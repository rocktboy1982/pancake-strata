// include/strata/kernels/qsa_split.hpp - STRATA_QSA_SPLIT_GRID (LEADS.md Part O O9): the host rule of the decode attention's persistent-style grid.
//
// The caminus authors' note ("the grid follows the card": make the number of attention splits equal to the workgroups that run at once, and cut
// splits in whole 64-position chunks; one extra round of tasks costs a whole task) read for OUR kernel.  Ours already cuts the selected cells in
// 64-cell chunks, one block per (chunk, KV head, query) with the grid (n_chunks, n_head_kv, n_q), so nothing needs re-chunking; the lever is the
// NUMBER OF BLOCKS: with `target` workgroups wanted in all, each (KV head, query) gets `blocks = clamp(target / (n_head_kv n_q), 1, n_chunks)` blocks and
// block b visits the chunks b, b + blocks, b + 2 blocks, ... in order (attn_chunk_split_kernel).  Every chunk is still computed by the unchanged
// attn_chunk_body and writes its own partial slot, so the partials, the merge and the output are bit for bit the default's: only the schedule moves.
// Pure functions, no GPU: tested by src/kernels/qsa_split_test.cpp (every chunk exactly once, in order inside a block, the default untouched).
#pragma once

#include <cstdint>
#include <cstdlib>

namespace strata::kernels {

// the blocks per (KV head, query) for `target` workgroups in all; 0 = no split (the default grid: one block per chunk)
inline int qsa_split_blocks(int64_t target, int64_t n_head_kv, int64_t n_q, int64_t n_chunks) {
    if (target <= 0 || n_head_kv <= 0 || n_q <= 0 || n_chunks <= 1) return 0;
    int64_t b = target / (n_head_kv * n_q);
    if (b < 1) b = 1;
    return b >= n_chunks ? 0 : int(b);   // as many blocks as chunks is the default grid
}

// the value of STRATA_QSA_SPLIT_GRID: a positive integer; unset, empty, 0 or anything else means off
inline int64_t qsa_split_target(const char* env) {
    if (!env || !*env) return 0;
    char* end = nullptr;
    const long long v = std::strtoll(env, &end, 10);
    return (end && *end == '\0' && v > 0) ? int64_t(v) : 0;
}

// the chunk number block `b` of `blocks` visits at step `i` (the loop `for (c = b; c < n_chunks; c += blocks)`), -1 past the end
inline int qsa_split_chunk(int b, int blocks, int n_chunks, int i) {
    const int64_t c = int64_t(b) + int64_t(i) * blocks;
    return c < n_chunks ? int(c) : -1;
}

// ---- STRATA_ATTN_SPLIT_OCC=1 (LEADS.md Part V #13 / Part O O9): the target is the number of workgroups RESIDENT AT ONCE on the card ----
// resident = (multiprocessors) x (workgroups of this kernel per multiprocessor).  The engine asks the runtime for both
// (cudaDeviceGetAttribute MultiProcessorCount and cudaOccupancyMaxActiveBlocksPerMultiprocessor of the split kernel instance, which sees its real
// VGPR / LDS use), so the unit of the two numbers is the same on every backend (RDNA reports WGPs, not CUs: 42 on the RX 7900 XT's 84 CUs).
// An explicit STRATA_QSA_SPLIT_GRID=N wins.  The split only moves the schedule (every chunk keeps its own partial slot and the merge is unchanged),
// so the output is bit for bit the default's.
inline bool qsa_split_occ_env(const char* env) { return env != nullptr && env[0] == '1' && env[1] == '\0'; }

inline int64_t qsa_split_resident(int64_t multiprocessors, int64_t blocks_per_mp) {
    return (multiprocessors > 0 && blocks_per_mp > 0) ? multiprocessors * blocks_per_mp : 0;
}

// the target `qsa_split_blocks` gets: the explicit grid when given, else the resident count when the occupancy switch is on, else 0 (no split)
inline int64_t qsa_split_effective_target(int64_t explicit_target, bool occ_on, int64_t resident) {
    if (explicit_target > 0) return explicit_target;
    return occ_on && resident > 0 ? resident : 0;
}

// Host model of workgroups per WGP on gfx1100 (wave32, WGP mode, 4 SIMD32 per WGP) from a compile report's numbers; the engine does NOT use it (it asks
// the runtime): it is the cross-check of the rule against the reports (tools/pancake/hipc_check.py: VGPRs, LDS bytes) and the fallback arithmetic of the
// box recipe.  1536 VGPRs per SIMD lane slot, allocated in steps of 24 (LLVM getVGPRAllocGranule, GFX11 full VGPRs, wave32), 16 waves per SIMD at most,
// 128 KiB LDS per WGP allocated in steps of 512 bytes.
inline int qsa_split_model_blocks_per_wgp(int vgprs, int lds_bytes, int threads) {
    if (vgprs < 1 || threads < 1 || lds_bytes < 0) return 0;
    const int waves_per_wg = (threads + 31) / 32;
    const int alloc = ((vgprs + 23) / 24) * 24;
    int w = 1536 / alloc;
    if (w > 16) w = 16;
    int n = (4 * w) / waves_per_wg;
    if (lds_bytes > 0) {
        const int lds = ((lds_bytes + 511) / 512) * 512;
        const int by_lds = 131072 / lds;
        if (by_lds < n) n = by_lds;
    }
    return n;
}

}  // namespace strata::kernels
