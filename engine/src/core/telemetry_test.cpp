// src/core/telemetry_test.cpp - MOD_PLAN B4 STRATA_TELEMETRY: the per-request counters (core/telemetry.hpp), CPU only.
// Worked windows, histogram edges, the expert union and the tier counts against a brute-force count on random windows,
// the CPU-critical rule, the cap deltas, the request-end line and the DONE fields, and "off counts nothing".
#include "strata/core/telemetry.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace strata::core;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)
#define CHECK_NEAR(a, b, e) do { if (std::fabs((double) (a) - (double) (b)) > (e)) { std::fprintf(stderr, "FAIL %s:%d %s ~ %s (%g vs %g)\n", __FILE__, __LINE__, #a, #b, (double) (a), (double) (b)); ++fails; } } while (0)

namespace {

const TelemetryWindowTiming kNoTiming{};

TelemetryWindowTiming timing(double wait, double pool, double run) {
    TelemetryWindowTiming t;
    t.have = true; t.wait_ms = wait; t.pool_ms = pool; t.run_ms = run;
    return t;
}

void test_tier_of_kind() {
    CHECK(RequestTelemetry::tier_of_kind(0) == 0);
    CHECK(RequestTelemetry::tier_of_kind(1) == 1);
    CHECK(RequestTelemetry::tier_of_kind(2) == 2);
    CHECK(RequestTelemetry::tier_of_kind(-1) == 3);
    CHECK(RequestTelemetry::tier_of_kind(-2) == 4);
    CHECK(RequestTelemetry::tier_of_kind(7) == -1);
    CHECK(RequestTelemetry::tier_of_kind(-3) == -1);
    CHECK(!RequestTelemetry::env_on(nullptr));
    CHECK(!RequestTelemetry::env_on(""));
    CHECK(!RequestTelemetry::env_on("0"));
    CHECK(RequestTelemetry::env_on("1"));
}

void test_off_counts_nothing() {
    RequestTelemetry t;   // off by default
    CHECK(!t.on());
    const int32_t ids[4] = {1, 2, 3, 4}, kind[4] = {0, 0, -1, -1};
    t.begin_request(TelemetryCaps{});
    t.layer(8, 2, 2, ids, kind, 100);
    t.window_end(2, false, timing(1, 2, 3));
    const auto s = t.snapshot(TelemetryCaps{});
    CHECK(s.windows == 0 && s.windows_all == 0 && s.layer_windows() == 0 && s.entries_total() == 0 && s.req == 0);
}

void test_worked_window() {
    RequestTelemetry t;
    t.enable(true);
    t.begin_request(TelemetryCaps{});
    // 3 rows x top-2, 2 layers.  layer 0: ids {1,2},{2,3},{3,1} -> union 3; kinds VRAM,VRAM,CPU,CPU,skip,VRAM
    const int32_t ids0[6] = {1, 2, 2, 3, 3, 1}, kd0[6] = {0, 0, 0, -1, -2, 0};
    // layer 1: all the same expert -> union 1
    const int32_t ids1[6] = {5, 5, 5, 5, 5, 5}, kd1[6] = {1, 1, 1, 1, 1, 1};
    t.layer(8, 3, 2, ids0, kd0, 1000);
    t.layer(8, 3, 2, ids1, kd1, 1000);
    t.window_end(3, false, kNoTiming);
    const auto s = t.snapshot(TelemetryCaps{});
    CHECK(s.windows == 1 && s.rows_hist[3] == 1 && s.layer_windows() == 2);
    CHECK_NEAR(s.union_mean(), 2.0, 1e-9);
    CHECK_NEAR(s.union_mean_rows(3), 2.0, 1e-9);
    CHECK(s.union_mean_rows(2) < 0);
    CHECK(s.union_hist[3] == 1 && s.union_hist[1] == 1);
    // entries: layer0 VRAM 4 (ids 1,2,2,1 -> kinds 0,0,0,0)... recount: kinds 0,0,0,-1,-2,0 -> VRAM 4, CPU 1, skip 1; layer1 PCIe 6
    CHECK(s.entries[0] == 4 && s.entries[3] == 1 && s.entries[4] == 1 && s.entries[1] == 6 && s.entries[2] == 0);
    // distinct by first occurrence: layer0 id1 VRAM, id2 VRAM, id3 CPU; layer1 id5 PCIe
    CHECK(s.distinct[0] == 2 && s.distinct[3] == 1 && s.distinct[1] == 1 && s.distinct[4] == 0);
    CHECK(s.tier_bytes(0) == 2000 && s.tier_bytes(1) == 1000);
    CHECK_NEAR(s.tier_pct(1), 100.0 * 6 / 12, 1e-9);
}

void test_histogram_edges() {
    RequestTelemetry t;
    t.enable(true);
    t.begin_request(TelemetryCaps{});
    const int32_t id[1] = {0}, kd[1] = {0};
    for (int rows : {0, 1, 2, 16, 17, 40}) {
        t.layer(4, 1, 1, id, kd, 0);
        t.window_end(rows, false, kNoTiming);
    }
    auto s = t.snapshot(TelemetryCaps{});
    CHECK(s.windows == 6);
    CHECK(s.rows_hist[1] == 2);    // rows 0 and 1
    CHECK(s.rows_hist[2] == 1);
    CHECK(s.rows_hist[16] == 3);   // 16, 17, 40
    int64_t sum = 0;
    for (int m = 1; m <= RequestTelemetry::kMaxRows; ++m) sum += s.rows_hist[m];
    CHECK(sum == s.windows);       // the acceptance: the histogram sums to the window count
    // the union bin clamps: 16 rows x 10 experts with distinct ids = 160 distinct
    RequestTelemetry u;
    u.enable(true);
    u.begin_request(TelemetryCaps{});
    std::vector<int32_t> ids(160);
    for (int i = 0; i < 160; ++i) ids[(size_t) i] = i;
    u.layer(512, 16, 10, ids.data(), nullptr, 0);
    u.window_end(16, false, kNoTiming);
    s = u.snapshot(TelemetryCaps{});
    CHECK(s.union_hist[RequestTelemetry::kUnionBins - 1] == 1);
    CHECK_NEAR(s.union_mean(), 160.0, 1e-9);
    CHECK(s.entries_total() == 0);   // no kind array: no tier counted
}

void test_merged_dropped_and_unrouted() {
    RequestTelemetry t;
    t.enable(true);
    t.begin_request(TelemetryCaps{});
    const int32_t id[2] = {1, 2}, kd[2] = {0, 0};
    t.layer(8, 1, 2, id, kd, 0);
    t.window_end(9, true, kNoTiming);              // a merged first window: dropped with its layers
    t.window_end(1, false, kNoTiming);             // a window with no routed layer (a path that did not report)
    t.layer(8, 1, 2, id, kd, 0);
    t.drop_window();                               // an uncommitted window
    t.layer(8, 1, 2, id, kd, 0);
    t.window_end(1, false, kNoTiming);
    const auto s = t.snapshot(TelemetryCaps{});
    CHECK(s.windows == 1 && s.windows_all == 2);
    CHECK(s.layer_windows() == 1 && s.entries_total() == 2);
}

void test_union_vs_brute_force() {
    std::mt19937 rng(12345);
    for (int trial = 0; trial < 200; ++trial) {
        const int n_expert = 8 + (int) (rng() % 120);
        const int k = 1 + (int) (rng() % 10);
        RequestTelemetry t;
        t.enable(true);
        t.begin_request(TelemetryCaps{});
        int64_t want_union = 0, want_layers = 0;
        int64_t want_entries[RequestTelemetry::kTiers] = {}, want_distinct[RequestTelemetry::kTiers] = {};
        const int windows = 1 + (int) (rng() % 5);
        std::map<int, int64_t> rows_want;
        for (int w = 0; w < windows; ++w) {
            const int rows = 1 + (int) (rng() % 18);
            const int layers = 1 + (int) (rng() % 4);
            for (int l = 0; l < layers; ++l) {
                std::vector<int32_t> ids((size_t) (rows * k)), kd((size_t) (rows * k));
                static const int kinds[5] = {0, 1, 2, -1, -2};
                for (int tk = 0; tk < rows; ++tk) {   // k distinct experts per token (the router), from a small pool so rows share
                    std::set<int> used;
                    for (int j = 0; j < k; ++j) {
                        int e;
                        do { e = (int) (rng() % (uint32_t) std::min(n_expert, 20)); } while (used.count(e) && (int) used.size() < std::min(n_expert, 20));
                        used.insert(e);
                        ids[(size_t) (tk * k + j)] = e;
                        kd[(size_t) (tk * k + j)] = kinds[rng() % 5];
                    }
                }
                std::set<int> seen;
                for (size_t i = 0; i < ids.size(); ++i) {
                    const int tier = RequestTelemetry::tier_of_kind(kd[i]);
                    ++want_entries[tier];
                    if (seen.insert(ids[i]).second) ++want_distinct[tier];
                }
                want_union += (int64_t) seen.size();
                ++want_layers;
                t.layer(n_expert, rows, k, ids.data(), kd.data(), 64);
            }
            t.window_end(rows, false, kNoTiming);
            ++rows_want[std::min(rows, RequestTelemetry::kMaxRows)];
        }
        const auto s = t.snapshot(TelemetryCaps{});
        CHECK(s.windows == windows);
        CHECK(s.layer_windows() == want_layers);
        CHECK_NEAR(s.union_mean(), (double) want_union / (double) want_layers, 1e-9);
        for (int tier = 0; tier < RequestTelemetry::kTiers; ++tier) {
            CHECK(s.entries[tier] == want_entries[tier]);
            CHECK(s.distinct[tier] == want_distinct[tier]);
        }
        int64_t sum = 0;
        for (int m = 1; m <= RequestTelemetry::kMaxRows; ++m) { CHECK(s.rows_hist[m] == rows_want[m]); sum += s.rows_hist[m]; }
        CHECK(sum == windows);
        int64_t hs = 0;
        for (int b = 0; b < RequestTelemetry::kUnionBins; ++b) hs += s.union_hist[b];
        CHECK(hs == want_layers);   // the union histogram counts every layer-window once
    }
}

void test_cpu_critical() {
    RequestTelemetry t;
    t.enable(true);
    t.begin_request(TelemetryCaps{});
    const int32_t id[2] = {1, 2}, kd[2] = {0, -1};
    const double wait[4] = {15.0, 1.0, 10.0, 3.0}, pool[4] = {2.0, 5.0, 10.0, 2.0}, run[4] = {20.0, 9.0, 24.0, 8.0};
    for (int i = 0; i < 4; ++i) {
        t.layer(8, 1, 2, id, kd, 0);
        t.window_end(1, false, timing(wait[i], pool[i], run[i]));
    }
    t.layer(8, 1, 2, id, kd, 0);
    t.window_end(1, false, kNoTiming);   // no timing for this one: not part of the share
    const auto s = t.snapshot(TelemetryCaps{});
    CHECK(s.windows == 5 && s.timed == 4 && s.critical == 2);   // windows 2 (5 >= 1) and 3 (10 >= 10)
    CHECK_NEAR(s.cpu_critical_pct(), 50.0, 1e-9);
    CHECK_NEAR(s.pool_ms, 19.0, 1e-9);
    CHECK_NEAR(s.cpu_exposed_pct(100.0), 19.0, 1e-9);
    CHECK(s.cpu_exposed_pct(0.0) < 0);
}

void test_caps_delta_and_reset() {
    RequestTelemetry t;
    t.enable(true);
    TelemetryCaps c0;
    c0.ecap_experts = 100; c0.ecap_entries = 150; c0.tail_experts = 7; c0.tail_entries = 9; c0.wskip_experts = 3;
    t.begin_request(c0);
    TelemetryCaps c1 = c0;
    c1.ecap_experts += 11; c1.ecap_entries += 20; c1.tail_experts += 2; c1.wskip_experts += 5;
    const auto s = t.snapshot(c1);
    CHECK(s.caps.ecap_experts == 11 && s.caps.ecap_entries == 20 && s.caps.tail_experts == 2 && s.caps.tail_entries == 0 &&
          s.caps.wskip_experts == 5);
    CHECK(s.req == 1);
    const int32_t id[2] = {1, 2}, kd[2] = {0, 0};
    t.layer(8, 1, 2, id, kd, 0);
    t.window_end(1, false, kNoTiming);
    t.begin_request(c1);   // the next request starts clean
    const auto s2 = t.snapshot(c1);
    CHECK(s2.windows == 0 && s2.entries_total() == 0 && s2.layer_windows() == 0 && s2.req == 2 && s2.caps.ecap_experts == 0);
}

void test_line_and_done_fields() {
    RequestTelemetry t;
    t.enable(true);
    t.begin_request(TelemetryCaps{});
    const int32_t id[4] = {1, 2, 2, 3}, kd[4] = {0, 0, -1, 1};
    t.layer(8, 2, 2, id, kd, 1000000);
    t.window_end(2, false, timing(10.0, 2.0, 14.0));
    const auto s = t.snapshot(TelemetryCaps{});
    TelemetryCounters c;
    c.hits = 91; c.lookups = 100; c.offloaded = 9;   // the existing line: 91.0% hit, 9 more over PCIe = 9/109 of all routed
    const std::string line = RequestTelemetry::format_line(s, 42, c, 50.0);
    CHECK(line.rfind("strata telemetry: req=1 tokens=42 windows=1", 0) == 0);
    CHECK(line.find(" hit=91.0% ") != std::string::npos);
    CHECK(line.find(" pcie=8.3% ") != std::string::npos);   // 9 / 109
    CHECK(line.find(" cpu=25.0% ") != std::string::npos);    // 1 of 4 entries
    CHECK(line.find(" union[M=1..12]=-/3.00/-/-/-/-/-/-/-/-/-/-") != std::string::npos);
    CHECK(line.find(" rows[M=1..12+]=0/1/0/0/0/0/0/0/0/0/0/0 ") != std::string::npos);
    CHECK(line.find(" cpu_critical_windows=0.0% ") != std::string::npos);
    CHECK(line.find(" cpu_exposed=4.0% ") != std::string::npos);   // pool 2.0 of 50.0 ms
    CHECK(line.find(" bytes_mb[vram/pcie/peer/cpu/skip]=2/1/0/0/0 ") != std::string::npos);
    CHECK(line.find(" ecap=0 tail=0 wskip=0") != std::string::npos);
    CHECK(line.find('\n') == std::string::npos);
    if (std::getenv("TELEMETRY_TEST_PRINT") != nullptr)   // the python parser's fixture: this line, then the DONE fields
        std::printf("%s\n%s\n", line.c_str(), RequestTelemetry::done_fields(s).c_str());
    const std::string df = RequestTelemetry::done_fields(s);
    CHECK(df == " union_mean=3.00 cpu_critical_pct=0.0");
    // nothing to say: no windows
    RequestTelemetry e;
    e.enable(true);
    e.begin_request(TelemetryCaps{});
    CHECK(RequestTelemetry::done_fields(e.snapshot(TelemetryCaps{})).empty());
    const std::string l2 = RequestTelemetry::format_line(e.snapshot(TelemetryCaps{}), 0, TelemetryCounters{}, 0.0);
    CHECK(l2.find(" hit=na pcie=na cpu=na skip=na ") != std::string::npos);
    CHECK(l2.find("cpu_critical_windows") == std::string::npos);
}

}  // namespace

int main() {
    test_tier_of_kind();
    test_off_counts_nothing();
    test_worked_window();
    test_histogram_edges();
    test_merged_dropped_and_unrouted();
    test_union_vs_brute_force();
    test_cpu_critical();
    test_caps_delta_and_reset();
    test_line_and_done_fields();
    if (fails != 0) { std::fprintf(stderr, "telemetry_test: %d failures\n", fails); return 1; }
    std::printf("telemetry_test ok\n");
    return 0;
}
