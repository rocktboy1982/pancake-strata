// Host model of STRATA_NH_TILE's work-item arithmetic (include/strata/prefill/nh_tile.hpp, used by native_h11p_kernel in moe_fused_iq.cu).  It builds the
// tile tables the way moe_fused.cu does (an expert's tiles are consecutive steps of 64 rows), cuts every expert into groups of G tiles (G = 2: the pair
// kernel, 3: 192 tokens, 4: 256) and runs the kernel's item lookup (prefix of groups, binary search, first tile, rows of the group) for every item, then
// checks what the kernel relies on: every row of every expert is covered by exactly one item, no item crosses the end of its expert, an item holds 1..64 G
// rows, and for G = 2 the result is the one of the arithmetic the pair kernel had before (the verbatim old expressions).  It is NOT a GPU test: the byte
// parity of the kernel is ctest hip_prefill_fused_iq_h11p_parity (needs gfx11 WMMA).
#include "strata/prefill/nh_tile.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

namespace nht = strata::prefill::fused::nht;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

constexpr int kTile = 64;   // kTileRows

struct Tab { std::vector<int> off, ts; std::vector<std::pair<int, int>> tiles; };   // tiles: (expert, first row)

static Tab build(const std::vector<int>& cnt) {
    Tab t;
    const int E = (int) cnt.size();
    t.off.assign((size_t) E + 1, 0);
    t.ts.assign((size_t) E + 1, 0);
    for (int e = 0; e < E; ++e) {
        const int nt = (cnt[(size_t) e] + kTile - 1) / kTile;
        t.off[(size_t) e + 1] = t.off[(size_t) e] + cnt[(size_t) e];
        t.ts[(size_t) e + 1] = t.ts[(size_t) e] + nt;
        for (int i = 0; i < nt; ++i) t.tiles.push_back({e, t.off[(size_t) e] + i * kTile});
    }
    return t;
}

// the kernel's lookup of item p (the prefix `spp` of groups, the binary search, the first tile, the rows) for experts [0, E)
static void run(const std::vector<int>& cnt, int g, int& launches) {
    const Tab t = build(cnt);
    const int E = (int) cnt.size();
    std::vector<int> spp((size_t) E + 1, 0);
    for (int e = 0; e < E; ++e) spp[(size_t) e + 1] = spp[(size_t) e] + nht::groups(t.ts[(size_t) e + 1] - t.ts[(size_t) e], g);
    const int nitems = spp[(size_t) E];
    std::vector<int> cover((size_t) t.off[(size_t) E], 0);
    for (int p = 0; p < nitems; ++p) {
        int lo = 0, hi = E - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (spp[(size_t) mid] <= p) lo = mid; else hi = mid - 1;
        }
        const int tile = nht::first_tile(t.ts[(size_t) lo], g, p, spp[(size_t) lo]);
        CHECK(tile >= t.ts[(size_t) lo] && tile < t.ts[(size_t) lo + 1]);
        const auto tl = t.tiles[(size_t) tile];
        const int e = tl.first, row0 = tl.second, nrows = nht::group_rows(g, kTile, row0, t.off[(size_t) e + 1]);
        CHECK(e == lo);
        CHECK(nrows >= 1 && nrows <= g * kTile);
        CHECK(row0 >= t.off[(size_t) e] && row0 + nrows <= t.off[(size_t) e + 1]);   // inside its expert
        for (int r = row0; r < row0 + nrows && r < (int) cover.size(); ++r) ++cover[(size_t) r];
        if (g == 2) {   // the arithmetic the pair kernel had: (tiles + 1) >> 1 groups, t = ts + 2 (p - spp), min(2 * kTileRows, rows left)
            CHECK(nht::groups(t.ts[(size_t) lo + 1] - t.ts[(size_t) lo], 2) == ((t.ts[(size_t) lo + 1] - t.ts[(size_t) lo] + 1) >> 1));
            CHECK(tile == t.ts[(size_t) lo] + 2 * (p - spp[(size_t) lo]));
            CHECK(nrows == std::min(2 * kTile, t.off[(size_t) e + 1] - row0));
        }
    }
    bool once = true;
    for (int c : cover) once = once && c == 1;
    CHECK(once);
    ++launches;
}

int main() {
    std::mt19937 rng(7);
    int launches = 0;
    for (int g = 2; g <= 4; ++g) {
        run({}, g, launches);
        run({0}, g, launches);
        run({1}, g, launches);
        run({63, 64, 65}, g, launches);
        run({127, 128, 129, 191, 192, 193, 255, 256, 257}, g, launches);   // the edges of every group size
        run({0, 0, 5, 0, 300, 0}, g, launches);
        for (int it = 0; it < 200; ++it) {
            const int E = 1 + (int) (rng() % 128);   // kMaxBatch experts at most
            std::vector<int> cnt((size_t) E);
            for (int& c : cnt) c = (rng() % 4 == 0) ? 0 : (int) (rng() % 700);
            run(cnt, g, launches);
        }
    }
    std::printf("nh_tile_sim: %d launches (G = 2, 3, 4), %s\n", launches, g_fail ? "FAILED" : "every row in exactly one item, G = 2 equals the old pair arithmetic");
    return g_fail ? 1 : 0;
}
