// Host test of tune_logic.hpp (no HIP, no GPU): clang++ -std=c++17 test_tune_logic.cpp -o test_tune_logic && ./test_tune_logic
// Run by terminal/tests/terminal/test_tune_hipblaslt_logic.py when a host C++ compiler is found.
#include "tune_logic.hpp"

#include <cstdio>
#include <cstdlib>

using namespace tune_logic;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)

static std::vector<Cand> cs(std::initializer_list<std::tuple<int, int, size_t, double>> l) {
    std::vector<Cand> v;
    for (auto &t : l) { Cand c; c.heuristic_index = std::get<0>(t); c.solution_id = std::get<1>(t); c.workspace = std::get<2>(t); c.ms = std::get<3>(t); v.push_back(c); }
    return v;
}

int main() {
    // median
    CHECK(median({}) == 0.0);
    CHECK(median({3.0}) == 3.0);
    CHECK(median({5.0, 1.0, 3.0}) == 3.0);
    CHECK(median({4.0, 1.0, 3.0, 2.0}) == 3.0);              // upper middle, as hl_h2h.cpp
    CHECK(median({1.0, 1.0, 100.0, 1.0, 1.0}) == 1.0);       // one outlier does not move it

    // successive halving
    {
        const std::vector<double> ms{5, 1, 4, 2, 3, 9, 8, 7, 6, 0.5};
        auto k = halving_select(ms, 3);
        CHECK((k == std::vector<size_t>{1, 3, 9}));
        CHECK(halving_select(ms, 0).size() == ms.size());
        CHECK(halving_select(ms, 10).size() == ms.size());
        CHECK(halving_select(ms, 99).size() == ms.size());
        auto t = halving_select({2.0, 2.0, 2.0, 1.0}, 2);     // tie: lower index first
        CHECK((t == std::vector<size_t>{0, 3}));
        CHECK(halving_select({}, 8).empty());
    }

    // margin rule
    CHECK(!keeps_incumbent(1.0, 0.5, 0.0));                    // legacy: never keeps
    CHECK(keeps_incumbent(1.0, 0.999, 0.2));                   // 0.1% faster: keep
    CHECK(keeps_incumbent(1.0, 0.998, 0.2));                   // exactly at the margin: not strictly faster, keep
    CHECK(!keeps_incumbent(1.0, 0.99, 0.2));                   // 1% faster: switch
    CHECK(keeps_incumbent(1.0, 1.0, 0.2));                     // tie
    CHECK(!keeps_incumbent(0.0, 0.5, 0.2));                    // bad incumbent time: no keep

    // shuffle determinism and permutation property
    {
        auto a = shuffled_order(10, 12345, 0), b = shuffled_order(10, 12345, 0), c = shuffled_order(10, 12345, 1), d = shuffled_order(10, 999, 0);
        CHECK(a == b);
        CHECK(a != c || a != d);                               // different rep / seed gives another order (this seed pair does)
        auto sorted = a; std::sort(sorted.begin(), sorted.end());
        for (size_t i = 0; i < sorted.size(); ++i) CHECK(sorted[i] == i);
        CHECK(shuffled_order(0, 1, 0).empty());
        CHECK((shuffled_order(1, 1, 0) == std::vector<size_t>{0}));
        // golden: the order is platform independent (splitmix64 + Fisher-Yates), so the box and the PC print the same sequence
        CHECK((shuffled_order(6, 12345, 0) == std::vector<size_t>{2, 5, 1, 0, 4, 3}));   // locked from the first run of this implementation
        std::printf("golden shuffled_order(6,12345,0) =");
        for (size_t x : shuffled_order(6, 12345, 0)) std::printf(" %zu", x);
        std::printf("\n");
    }

    // rotation sets under a memory budget
    {
        const size_t MiB = 1u << 20;
        CHECK(rotation_sets(100 * MiB, 256 * MiB, 8, 0, 100000 * MiB) == 3);          // ceil(256/100)
        CHECK(rotation_sets(10 * MiB, 256 * MiB, 8, 0, 100000 * MiB) == 8);           // capped at 8 sets
        CHECK(rotation_sets(300 * MiB, 256 * MiB, 8, 0, 100000 * MiB) == 1);          // one set is already beyond the footprint
        CHECK(rotation_sets(100 * MiB, 256 * MiB, 8, 0, 200 * MiB) == 1);             // 90% of 200 = 180: 1 set only
        CHECK(rotation_sets(100 * MiB, 256 * MiB, 8, 0, 350 * MiB) == 3);             // 3*100 = 300 <= 315
        CHECK(rotation_sets(100 * MiB, 256 * MiB, 8, 100 * MiB, 350 * MiB) == 2);     // fixed 100 + 2*100 = 300 <= 315
        CHECK(rotation_sets(100 * MiB, 0, 8, 0, 100000 * MiB) == 1);                  // rot 0: no rotation
        CHECK(rotation_sets(0, 256 * MiB, 8, 0, 100000 * MiB) == 1);
    }

    // workspace-cap filter
    CHECK(within_cap(0, 0));
    CHECK(within_cap(32u << 20, 32u << 20));
    CHECK(!within_cap((32u << 20) + 1, 32u << 20));

    // heuristic top-16
    {
        Cand c; c.heuristic_index = 15; CHECK(in_heuristic_top(c));
        c.heuristic_index = 16; CHECK(!in_heuristic_top(c));
        c.heuristic_index = -1; CHECK(!in_heuristic_top(c));
    }

    // pick_row: legacy rule (no incumbent, margin 0): the fastest within the engine workspace
    {
        const size_t E = 32u << 20;
        auto v = cs({{0, 981, 0, 3.0}, {1, 971, 0, 1.0}, {2, 972, 0, 2.0}});
        Pick p = pick_row(v, E, -1, 0.0);
        CHECK(p.best == 1 && p.overall == 1 && !p.needs_more_workspace && !p.kept_incumbent);
        // strict '<': a tie keeps the first
        auto t = cs({{0, 1, 0, 1.0}, {1, 2, 0, 1.0}});
        CHECK(pick_row(t, E, -1, 0.0).best == 0);
        // a faster candidate that needs more than the engine workspace is reported, never written
        auto w = cs({{0, 981, 0, 3.0}, {-1, 5000, 128u << 20, 1.0}, {1, 971, 8u << 20, 2.0}});
        Pick q = pick_row(w, E, -1, 0.0);
        CHECK(q.overall == 1 && q.best == 2 && q.needs_more_workspace);
        // every candidate needs more than the engine cap: no row
        auto x = cs({{-1, 1, 64u << 20, 1.0}});
        Pick r = pick_row(x, E, -1, 0.0);
        CHECK(r.best == -1 && r.overall == 0);
        CHECK(pick_row({}, E, -1, 0.0).best == -1);
        // incumbent kept inside the margin, replaced outside it
        auto m = cs({{0, 100, 0, 1.000}, {1, 200, 0, 0.999}});
        Pick k1 = pick_row(m, E, 100, 0.2);
        CHECK(k1.best == 0 && k1.kept_incumbent && k1.overall == 1);
        auto m2 = cs({{0, 100, 0, 1.000}, {1, 200, 0, 0.900}});
        Pick k2 = pick_row(m2, E, 100, 0.2);
        CHECK(k2.best == 1 && !k2.kept_incumbent);
        // margin 0 with an incumbent given: legacy winner rule
        CHECK(pick_row(m, E, 100, 0.0).best == 1);
        // incumbent not among the timed candidates
        Pick k3 = pick_row(m, E, 777, 0.2);
        CHECK(k3.best == 1 && k3.incumbent_missing && !k3.kept_incumbent);
        // an incumbent that needs more than the engine workspace cannot be kept
        auto big = cs({{0, 100, 64u << 20, 1.0}, {1, 200, 0, 1.0005}});
        Pick k4 = pick_row(big, E, 100, 0.2);
        CHECK(k4.best == 1 && k4.incumbent_missing);
        // ranks
        auto rk = cs({{0, 1, 0, 3.0}, {1, 2, 0, 1.0}, {2, 3, 0, 2.0}, {3, 4, 0, 2.0}});
        CHECK(rank_by_time(rk, 1) == 1 && rank_by_time(rk, 2) == 2 && rank_by_time(rk, 3) == 3 && rank_by_time(rk, 0) == 4);
    }

    // census line
    {
        const std::string j = rank_json("bf16", 8192, 10240, 2560, 10240, 4, true, 1, 6, 9);
        CHECK(j == "rank_json={\"dtype\":\"bf16\",\"T\":8192,\"N\":10240,\"K\":2560,\"ldy\":10240,\"winner_heuristic_index\":4,\"in_heuristic_top16\":true,"
                   "\"winner_rank_by_time\":1,\"heuristic0_rank_by_time\":6,\"candidates\":9}");
        CHECK(rank_json("f16", 1, 2, 3, 4, -1, false, 2, -1, 40).find("\"in_heuristic_top16\":false") != std::string::npos);
    }

    // incumbent table parser (the format tuning_file writes)
    {
        const std::string t = "# solution IDs are scoped to this hipBLASLt version and device architecture\r\n"
                              "STRATA_HIPBLASLT_TUNING_V1 gfx1100 100500\r\n"
                              "bf16 10240 2560 10240 8192 971\r\n"
                              "f16 320 10240 320 8192 1980\n"
                              "garbage line\n"
                              "f32 1 2 3 4 5\n";
        auto m = parse_table(t);
        CHECK(m.size() == 2);
        CHECK((m.at(PrevKey{"bf16", 10240, 2560, 10240, 8192}) == 971));
        CHECK((m.at(PrevKey{"f16", 320, 10240, 320, 8192}) == 1980));
        CHECK(m.find(PrevKey{"bf16", 1, 1, 1, 1}) == m.end());
    }

    if (failures) { std::printf("%d failure(s)\n", failures); return 1; }
    std::printf("tune_logic: all checks passed\n");
    return 0;
}
