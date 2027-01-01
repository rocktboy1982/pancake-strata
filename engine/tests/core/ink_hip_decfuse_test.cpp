// tests/core/ink_hip_decfuse_test.cpp - the host rules of STRATA_INK_DEC_FUSE (src/inkling2/hip/ink_hip_decfuse_rules.h): the parser, the row map
// of the fused QKV projection against the three launches it replaces, the thread layout of the router fusion, the last-block counters (one last
// block in every arrival order, the counter is zero again) and the K/V channels of the fused ShortConv.  No GPU, no model.
// MIT License - Copyright (c) 2026 Strata contributors
#include "ink_hip_decfuse_rules.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::inkling2::decfuse;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    CHECK(dec_fuse_parse(nullptr) == 0); CHECK(dec_fuse_parse("") == 0); CHECK(dec_fuse_parse("0") == 0); CHECK(dec_fuse_parse("1") == 1);
    CHECK(dec_fuse_parse("31") == 31); CHECK(dec_fuse_parse("16") == kFuseRouterMix); CHECK(dec_fuse_parse("32") == 0); CHECK(dec_fuse_parse("255") == 0);
    CHECK(dec_fuse_parse("-1") == 0); CHECK(dec_fuse_parse("+1") == 0); CHECK(dec_fuse_parse("1x") == 0); CHECK(dec_fuse_parse("x") == 0);
    CHECK(dec_fuse_parse("0x3") == 0); CHECK(dec_fuse_parse(" 1") == 0); CHECK(dec_fuse_parse("99999999999999999999") == 0);
    CHECK((kFuseQkv | kFuseKvSconv | kFuseAttn | kFuseRouter | kFuseRouterMix) == kFuseAll);
    CHECK((kFuseQkv & kFuseKvSconv) == 0 && (kFuseKvSconv & kFuseAttn) == 0 && (kFuseAttn & kFuseRouter) == 0 && (kFuseRouter & kFuseRouterMix) == 0);

    {   // multi-input QKV gemv against the three unfused launches: qrg + sink grid (qrg_n + n_sink + 7) / 8, k grid (kv_dim + 7) / 8, v grid (kv_dim + 7) / 8
        struct Dims { int q, r, kv, ns; };
        const Dims dd[] = {{3072, 24 * 16, 1024, 24}, {3072, 24 * 8, 1024, 24}, {4096, 32 * 16, 1024, 32}, {2048, 16 * 16, 512, 16}};
        for (const Dims& d : dd) {
            CHECK(qkv_layout_ok(d.q, d.r, d.kv));
            const int qrg_n = 2 * d.q + d.r;
            const int nb = qkv_gemv_blocks(d.q, d.r, d.kv, d.ns);
            CHECK(nb == (qrg_n + d.kv * 2 + d.ns + 7) / 8);
            // the unfused launches: block counts differ only by the sink rows that moved behind the k / v rows
            CHECK(nb == (qrg_n + 7) / 8 + (d.kv + 7) / 8 * 2 + (d.ns + 7) / 8);
            int per_seg[6] = {0, 0, 0, 0, 0, 0};
            for (int row = 0; row < nb * 8; ++row) {
                const QkvRow m = qkv_row_map(row, d.q, d.r, d.kv);
                if (row < qrg_n + 2 * d.kv + d.ns) ++per_seg[m.seg];
                // the shipped k_bf16_gemv1_qkvrg output rule, row by row
                if (row < d.q) CHECK(m.seg == kSegQ && m.idx == row);
                else if (row < d.q + d.r) CHECK(m.seg == kSegR && m.idx == row - d.q);
                else if (row < 2 * d.q + d.r) CHECK(m.seg == kSegG && m.idx == row - d.q - d.r);
                else if (row < qrg_n + d.kv) CHECK(m.seg == kSegK && m.idx == row - qrg_n);
                else if (row < qrg_n + 2 * d.kv) CHECK(m.seg == kSegV && m.idx == row - qrg_n - d.kv);
                else CHECK(m.seg == kSegSink && m.idx == row - qrg_n - 2 * d.kv);
            }
            CHECK(per_seg[kSegQ] == d.q && per_seg[kSegR] == d.r && per_seg[kSegG] == d.q && per_seg[kSegK] == d.kv && per_seg[kSegV] == d.kv && per_seg[kSegSink] == d.ns);
            // a block never mixes two activations: the 8 rows of a block share the selector of its first row
            for (int b = 0; b < nb; ++b) {
                const int sel = qkv_block_input(b, d.q, d.r, d.kv);
                for (int w = 0; w < 8; ++w) {
                    const int row = b * 8 + w;
                    if (row >= qrg_n + 2 * d.kv + d.ns) break;
                    const QkvRow m = qkv_row_map(row, d.q, d.r, d.kv);
                    const int want = m.seg == kSegK ? 1 : (m.seg == kSegV ? 2 : 0);   // sink rows read the Q input
                    CHECK(want == sel);
                }
            }
        }
        CHECK(!qkv_layout_ok(3072, 4, 1024)); CHECK(!qkv_layout_ok(3072, 384, 1020)); CHECK(!qkv_layout_ok(3070, 384, 1024));
    }

    {   // router fusion: the thread layout of the register-resident normalised input (i = tid + 256 * it, it = 0..3) is the loop order of
        // k_f32_gemv_hiocc (for (i = tid; i < k4; i += 256)) for every D the fused kernel accepts (D % 4 == 0, D <= 4096)
        int dims_checked = 0;
        for (int D = 4; D <= 4096; D += 4) {
            const int d4 = D >> 2;
            for (int tid = 0; tid < 256; ++tid) {
                std::vector<int> loop, regs;
                for (int i = tid; i < d4; i += 256) loop.push_back(i);
                for (int it = 0; it < 4; ++it) { const int i = tid + it * 256; if (i < d4) regs.push_back(i); }
                CHECK(loop == regs);
            }
            ++dims_checked;
        }
        CHECK(dims_checked == 1024);
        // one element past the 4 register slots would be silently dropped: D = 4100 (d4 = 1025) is outside the accepted range
        CHECK(((4100 >> 2) - 1) / 256 >= 4);
    }

    {   // last-block ticket protocol: every arrival order gives exactly one last block (ticket n - 1), which sees all n partials, and the counter ends at 0
        std::mt19937 rng(7);
        const int ns[] = {4, 128};
        for (int n : ns) {
            for (int rep = 0; rep < 200; ++rep) {
                std::vector<int> order(n); for (int i = 0; i < n; ++i) order[i] = i;
                std::shuffle(order.begin(), order.end(), rng);
                int counter = 0, lasts = 0, published = 0;
                bool saw_all = false;
                for (int blk : order) {
                    (void) blk;
                    ++published;                        // the block's partial is stored (and fenced) before its ticket
                    const int t = counter++;            // atomicAdd returns the old value
                    if (fuse_is_last(t, n)) { ++lasts; counter = 0; saw_all = (published == n); }
                }
                CHECK(lasts == 1 && saw_all && counter == 0);
            }
        }
        CHECK(fuse_attn_ticket(0, 0, 24) == 0 && fuse_attn_ticket(63, 23, 24) == 63 * 24 + 23);
        CHECK(fuse_router_ticket(0, 24) == kFuseMaxRows * 24 && fuse_router_ticket(kFuseMaxRows - 1, 24) == fuse_ticket_count(24) - 1);
        CHECK(fuse_attn_ticket(kFuseMaxRows - 1, 23, 24) < fuse_router_ticket(0, 24));   // the two families never share a counter
    }

    {   // fused ShortConv: the K / V head blocks (h, tid < head_dim) cover the kv_dim channels exactly once, and head = c / (C / n_heads) = h
        const int n_kv = 8, head_dim = 128, C = n_kv * head_dim;
        std::vector<int> hits(C, 0);
        for (int h = 0; h < n_kv; ++h)
            for (int tid = 0; tid < 128; ++tid) {
                if (tid >= head_dim) continue;
                const int c = h * head_dim + tid;
                ++hits[c];
                CHECK(c / (C / n_kv) == h);
            }
        for (int c = 0; c < C; ++c) CHECK(hits[c] == 1);
    }

    {   // k / v rows: the shipped k_bf16_gemv1_lds adds `bias ? bias[row] : 0.0f`, which turns -0.0 into +0.0; the fused kernel keeps that add
        volatile float nz = -0.0f, pz = 0.0f;
        const float r = nz + pz;
        unsigned u; std::memcpy(&u, &r, 4);
        CHECK(u == 0u);                                  // +0.0, not -0.0: the add is observable, so the kernel must keep it
        volatile float x = 1.5f;
        const float s = x + pz; CHECK(s == 1.5f);
    }

    std::printf("ink_hip_decfuse_test: %s\n", failed ? "FAILED" : "ok");
    return failed ? 1 : 0;
}
