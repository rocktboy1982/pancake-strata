// src/kernels/qsa_split_test.cpp - host test of include/strata/kernels/qsa_split.hpp (LEADS.md Part O O9, STRATA_QSA_SPLIT_GRID): the rule that maps a target
// workgroup count to blocks per (KV head, query) and the chunks each block visits.  No GPU: the kernel's loop is `for (c = b; c < n_chunks; c += blocks)`,
// which qsa_split_chunk spells; the test checks that this visits every chunk exactly once and that the default is untouched.
#include "strata/kernels/qsa_split.hpp"

#include <cstdio>
#include <cstdint>
#include <vector>

using namespace strata::kernels;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

int main() {
    // default: off values change nothing
    CHECK(qsa_split_target(nullptr) == 0 && qsa_split_target("") == 0 && qsa_split_target("0") == 0 && qsa_split_target("-3") == 0 && qsa_split_target("12x") == 0);
    CHECK(qsa_split_target("84") == 84 && qsa_split_target("1") == 1);
    CHECK(qsa_split_blocks(0, 2, 8, 32) == 0 && qsa_split_blocks(84, 2, 8, 1) == 0 && qsa_split_blocks(84, 0, 8, 32) == 0);
    // 84 workgroups over 2 KV heads x 1 query: 42 blocks per (head, query), 32 chunks: as many blocks as chunks, so the default grid
    CHECK(qsa_split_blocks(84, 2, 1, 32) == 0);
    CHECK(qsa_split_blocks(32, 2, 1, 32) == 16);       // 16 blocks, two chunks each
    CHECK(qsa_split_blocks(8, 2, 8, 32) == 1);         // fewer targets than (head, query) pairs: one block each, never zero
    CHECK(qsa_split_blocks(168, 2, 8, 32) == 10);      // 168 / 16 = 10 blocks for 32 chunks: uneven, still exact
    // every chunk exactly once, ascending inside a block, for a range of shapes
    for (int n_chunks : {2, 3, 7, 16, 32, 33, 64}) {
        for (int blocks = 1; blocks < n_chunks; ++blocks) {
            std::vector<int> seen(size_t(n_chunks), 0);
            for (int b = 0; b < blocks; ++b) {
                int last = -1;
                for (int i = 0;; ++i) {
                    const int c = qsa_split_chunk(b, blocks, n_chunks, i);
                    if (c < 0) break;
                    CHECK(c > last && c < n_chunks && c % blocks == b);
                    last = c;
                    ++seen[size_t(c)];
                }
            }
            for (int c = 0; c < n_chunks; ++c) CHECK(seen[size_t(c)] == 1);
        }
    }
    // a block with no chunk (b >= n_chunks cannot happen when blocks < n_chunks, but the function must not index past the end)
    CHECK(qsa_split_chunk(5, 6, 5, 0) == -1);
    // ---- STRATA_ATTN_SPLIT_OCC (LEADS.md Part V #13): the occupancy target ----
    CHECK(!qsa_split_occ_env(nullptr) && !qsa_split_occ_env("") && !qsa_split_occ_env("0") && !qsa_split_occ_env("11") && !qsa_split_occ_env("true") && qsa_split_occ_env("1"));
    CHECK(qsa_split_resident(42, 8) == 336 && qsa_split_resident(42, 4) == 168 && qsa_split_resident(0, 8) == 0 && qsa_split_resident(42, 0) == 0 && qsa_split_resident(-1, 8) == 0);
    // explicit grid wins; occ off is 0 whatever the resident count says; occ on without an answer from the runtime is 0
    CHECK(qsa_split_effective_target(100, true, 336) == 100 && qsa_split_effective_target(100, false, 336) == 100);
    CHECK(qsa_split_effective_target(0, false, 336) == 0 && qsa_split_effective_target(0, true, 0) == 0 && qsa_split_effective_target(0, true, 336) == 336);
    // the model against the compile reports (ROCm 10.2.0 and 6.2, gfx1100, qsa_decode_attn.cu attn_chunk_split_kernel, THREADS = 256, LDS 15,872 B):
    // plain forms 47..52 VGPRs = 16 waves per SIMD = 8 workgroups per WGP (4 per CU); lane-cell forms 163..165 VGPRs = 9 waves per SIMD = 4 per WGP (2 per CU)
    for (int v : {47, 50, 51, 52}) CHECK(qsa_split_model_blocks_per_wgp(v, 15872, 256) == 8);
    for (int v : {163, 164, 165}) CHECK(qsa_split_model_blocks_per_wgp(v, 15872, 256) == 4);
    CHECK(qsa_split_resident(42, qsa_split_model_blocks_per_wgp(52, 15872, 256)) == 336);    // the RX 7900 XT: 84 CUs = 42 WGPs
    CHECK(qsa_split_resident(42, qsa_split_model_blocks_per_wgp(164, 15872, 256)) == 168);
    CHECK(qsa_split_resident(48, qsa_split_model_blocks_per_wgp(52, 15872, 256)) == 384);    // a 96-CU card (W7900) = 48 WGPs: its own count, not the XT's
    CHECK(qsa_split_model_blocks_per_wgp(0, 100, 256) == 0 && qsa_split_model_blocks_per_wgp(40, 70000, 256) == 1 && qsa_split_model_blocks_per_wgp(40, 140000, 256) == 0);

    // (1) the default: with the switch off (or no answer) the launched block count is the old rule's for EVERY context 1..131072, every head count and query count
    const int64_t heads[] = {1, 2, 4, 8};
    const int64_t card_resident[] = {0, 168, 336, 384, 1536};   // 0 = the runtime gave no answer
    int64_t checked = 0;
    for (int64_t ctx = 1; ctx <= 131072; ++ctx) {
        const int64_t n_chunks = (ctx + 63) / 64;
        for (int64_t nkv : heads) {
            for (int64_t nq : {1, 2, 3, 5, 8, 12, 16}) {
                const int old_b = qsa_split_blocks(0, nkv, nq, n_chunks);       // the old rule with no grid switch
                for (int64_t res : card_resident) {
                    const int off_b = qsa_split_blocks(qsa_split_effective_target(0, false, res), nkv, nq, n_chunks);
                    CHECK(off_b == old_b && old_b == 0);                            // 0 = the default grid: one block per chunk
                }
                ++checked;
            }
        }
    }
    // (2) with the switch on: never fewer than the old rule's minimum (one block per (head, query)), never more than the chunk buffer holds (blocks < chunks, else the
    // default grid), never more workgroups in all than the resident count (once the one-per-pair floor is met), never more than the default grid, monotone
    for (int64_t res : {42, 168, 336, 384, 1536}) {
        for (int64_t nkv : heads) {
            for (int64_t nq : {1, 2, 3, 5, 8, 12, 16}) {
                int64_t prev_launched = 0;
                for (int64_t n_chunks = 1; n_chunks <= 2048; ++n_chunks) {         // 2048 chunks = 131072 cells
                    const int b = qsa_split_blocks(qsa_split_effective_target(0, true, res), nkv, nq, n_chunks);
                    const int64_t launched = b > 0 ? b : n_chunks;                 // blocks per (head, query) actually launched
                    CHECK(launched >= 1 && launched <= n_chunks);                  // the minimum of one, the buffer's chunk count
                    CHECK(b == 0 || b < n_chunks);                                 // a split is only ever a real reduction
                    CHECK(launched * nkv * nq <= (res > nkv * nq ? res : nkv * nq) || b == 0);   // never above the resident count (or the floor of one per pair)
                    CHECK(launched >= prev_launched);                              // more context never launches fewer blocks per pair
                    prev_launched = launched;
                }
            }
        }
    }
    for (int64_t nkv : heads) {          // monotone in the resident count (a bigger card never gets fewer blocks) and in the query count (more queries never more blocks per pair)
        for (int64_t n_chunks : {2, 9, 100, 777, 2048}) {
            int last_b = 0;
            for (int64_t res = 1; res <= 3000; ++res) {
                const int b = qsa_split_blocks(res, nkv, 4, n_chunks);
                const int64_t l = b > 0 ? b : n_chunks;
                CHECK(l >= last_b);
                last_b = int(l);
            }
            int last_q = 1 << 30;
            for (int64_t nq = 1; nq <= 64; ++nq) {
                const int b = qsa_split_blocks(336, nkv, nq, n_chunks);
                const int64_t l = b > 0 ? b : n_chunks;
                CHECK(l <= last_q);
                last_q = int(l);
            }
        }
    }
    // (3) every chunk is visited exactly once at the OCC block counts (the merge reads the same partial slots, so the output is the default's), for every chunk count
    for (int64_t res : {168, 336}) {
        for (int64_t nq : {1, 4, 12}) {
            for (int n_chunks = 2; n_chunks <= 600; ++n_chunks) {
                const int blocks = qsa_split_blocks(res, 2, nq, n_chunks);
                if (blocks == 0) continue;
                int visits = 0;
                for (int bb = 0; bb < blocks; ++bb)
                    for (int i = 0;; ++i) {
                        const int c = qsa_split_chunk(bb, blocks, n_chunks, i);
                        if (c < 0) break;
                        CHECK(c % blocks == bb);
                        ++visits;
                    }
                CHECK(visits == n_chunks);
            }
        }
    }
    std::printf("qsa_split_test: OCC rules checked on %lld (context, heads, queries) cells\n", (long long) checked);
    if (g_fail) { std::printf("qsa_split_test: %d FAILED\n", g_fail); return 1; }
    std::printf("qsa_split_test: ok\n");
    return 0;
}
