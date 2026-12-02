// Host model of STRATA_NH_DYNQ's claim protocol (include/strata/prefill/nh_dynq.hpp, used by native_h11p_kernel in moe_fused_iq.cu).  It runs the same
// steps with std::atomic and one thread per block, with random delays standing in for items of different cost, and checks what the kernel relies on:
// every item below nwork runs exactly once whatever the grid and the timing, no block runs an item >= nwork, a block with no first item (grid > nwork)
// is harmless, and the counters are back at zero after every launch (so the slot is reusable with no memset).  It is NOT a GPU test: the byte parity of
// the kernel is ctest hip_prefill_fused_iq_h11p_parity (needs gfx11 WMMA).
#include "strata/prefill/nh_dynq.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <random>
#include <thread>
#include <vector>

namespace nhq = strata::prefill::fused::nhq;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

// one launch of `grid` blocks over `nwork` items on the counters `ctr` (two ints, zero at rest); returns how many times each item ran
static std::vector<int> launch(std::atomic<int>* ctr, int grid, int nwork, unsigned seed, bool delays) {
    std::vector<std::atomic<int>> ran((size_t) std::max(nwork, 1));
    for (auto& r : ran) r.store(0);
    std::vector<std::thread> blocks;
    for (int b = 0; b < grid; ++b)
        blocks.emplace_back([&, b] {
            std::mt19937 rng(seed * 7919u + (unsigned) b);
            for (int w = nhq::first_item(b); w < nwork;) {
                ran[(size_t) w].fetch_add(1);
                if (delays && (rng() & 3) == 0) std::this_thread::sleep_for(std::chrono::microseconds(rng() % 200));
                w = nhq::item_of_ticket(ctr[0].fetch_add(1), grid);   // the ticket of the next item, taken at the end of this one
            }
            // (a block whose first item is >= nwork never enters the loop and takes no ticket)
            if (nhq::is_last_block(ctr[1].fetch_add(1), grid)) {
                ctr[0].exchange(0);
                ctr[1].exchange(0);
            }
        });
    for (auto& t : blocks) t.join();
    std::vector<int> out((size_t) nwork);
    for (int i = 0; i < nwork; ++i) out[(size_t) i] = ran[(size_t) i].load();
    return out;
}

int main() {
    std::atomic<int> ctr[2];
    ctr[0].store(0);
    ctr[1].store(0);
    int launches = 0;
    const int grids[] = {1, 2, 5, 17, 64};
    const int works[] = {0, 1, 3, 5, 17, 100, 1000};
    for (int g : grids)
        for (int n : works)
            for (unsigned seed = 1; seed <= 3; ++seed) {
                const std::vector<int> ran = launch(ctr, g, n, seed, n <= 100);
                bool once = true;
                for (int c : ran) once = once && c == 1;
                CHECK(once);                          // every item exactly once
                CHECK(ctr[0].load() == 0 && ctr[1].load() == 0);   // counters at rest: the next launch needs no memset
                ++launches;
            }
    std::printf("nh_dynq_sim: %d launches, %s\n", launches, g_fail ? "FAILED" : "all items ran exactly once, counters back at zero");
    return g_fail ? 1 : 0;
}
