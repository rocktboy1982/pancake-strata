// src/core/hot_overlay_test.cpp - LEADS.md S15, STRATA_HOT_OVERLAY: the host rules of core/hot_overlay.hpp (HOV1 manifest, blob bytes,
// selection, plan).  Host only, no GPU, no engine.  The golden selection vector is the same one tools/pancake/test_hot_overlay.py pins.
#include "strata/core/hot_overlay.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::core;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)

static void put32(std::vector<uint8_t>& b, size_t at, uint32_t v) { std::memcpy(b.data() + at, &v, 4); }
static void put16(std::vector<uint8_t>& b, size_t at, uint16_t v) { std::memcpy(b.data() + at, &v, 2); }
static void put64(std::vector<uint8_t>& b, size_t at, uint64_t v) { std::memcpy(b.data() + at, &v, 8); }

// a valid file: 2 entries (layer 0 expert 3, layer 1 expert 7), gu Q2_0 / down Q5_0, blobs of zeros
static std::vector<uint8_t> make(uint32_t gu = 42, uint32_t d = 6) {
    const uint32_t n_embd = 2560, n_ff = 640;
    const int64_t bb = hot_blob_bytes((int) gu, (int) d, n_embd, n_ff);
    const uint64_t table_end = 32 + 2 * 24;
    const uint64_t o0 = (table_end + 63) / 64 * 64, o1 = (o0 + (uint64_t) bb + 63) / 64 * 64;
    std::vector<uint8_t> b((size_t) (o1 + (uint64_t) bb), 0);
    std::memcpy(b.data(), "HOV1", 4);
    put32(b, 4, 1); put32(b, 8, 48); put32(b, 12, 512); put32(b, 16, n_embd); put32(b, 20, n_ff); put32(b, 24, 2); put32(b, 28, 1382400);
    const struct { uint16_t l, e; uint64_t off; } es[2] = {{0, 3, o0}, {1, 7, o1}};
    for (int i = 0; i < 2; ++i) {
        const size_t q = 32 + (size_t) i * 24;
        put16(b, q, es[i].l); put16(b, q + 2, es[i].e); put32(b, q + 4, gu); put32(b, q + 8, d); put32(b, q + 12, (uint32_t) bb); put64(b, q + 16, es[i].off);
    }
    return b;
}

static bool parse(const std::vector<uint8_t>& b, HotManifest& m, std::string& err) {
    return hot_manifest_parse(b.data(), b.size(), b.size(), m, err);
}

int main() {
    // blob bytes: the base pack and the overlay candidates for 2560 x 640
    CHECK(hot_blob_bytes(42, 42, 2560, 640) == 1382400);   // Q2_0 everywhere = the daily pack's expert
    CHECK(hot_blob_bytes(42, 6, 2560, 640) == 2048000);    // down Q5_0: 921,600 + 2560 * 440
    CHECK(hot_blob_bytes(8, 8, 2560, 640) == 5222400);     // Q8_0 everywhere
    CHECK(hot_blob_bytes(12, 6, 2560, 640) == 2969600);    // gate/up Q4_K, down Q5_0
    CHECK(hot_blob_bytes(30, 30, 2560, 640) == 9830400);   // BF16 everywhere (not servable by today's kernels)
    CHECK(hot_blob_bytes(42, 13, 2560, 640) == 0);         // a K-quant down cannot hold 640 values per row
    CHECK(hot_blob_bytes(99, 42, 2560, 640) == 0);         // unknown type
    CHECK(hot_row_bytes(42, 2560) == 720 && hot_row_bytes(42, 640) == 180 && hot_row_bytes(6, 640) == 440 && hot_row_bytes(8, 640) == 680);
    CHECK(hot_row_bytes(42, 100) == 0);

    // a valid manifest parses
    {
        const auto b = make();
        HotManifest m;
        std::string err;
        CHECK(parse(b, m, err));
        CHECK(m.entries.size() == 2 && m.entries[1].layer == 1 && m.entries[1].expert == 7 && m.base_blob == 1382400);
        const HotPlan p = hot_plan(m, 0, 1382400);
        CHECK(p.entries == 2 && p.overlay_bytes == 2 * 2048000ull && p.extra_bytes == 2 * (2048000 - 1382400));
        CHECK(p.slots_displaced == 1);   // 1,331,200 extra bytes fit in one 1,382,400 slot
        CHECK(hot_plan(m, 0, 0).slots_displaced == 0);
    }
    // refusals: each mutation of a valid file is refused with a reason
    // each entry: a name and a mutation of a valid file
    struct Mut { const char* what; void (*fn)(std::vector<uint8_t>&); };
    const Mut muts[] = {
        {"magic", [](std::vector<uint8_t>& b) { b[0] ^= 1; }},
        {"version", [](std::vector<uint8_t>& b) { put32(b, 4, 2); }},
        {"zero layers", [](std::vector<uint8_t>& b) { put32(b, 8, 0); }},
        {"zero experts", [](std::vector<uint8_t>& b) { put32(b, 12, 0); }},
        {"count above layers x experts", [](std::vector<uint8_t>& b) { put32(b, 24, 48 * 512 + 1); }},
        {"layer out of range", [](std::vector<uint8_t>& b) { put16(b, 32, 48); }},
        {"expert out of range", [](std::vector<uint8_t>& b) { put16(b, 34, 512); }},
        {"duplicate key", [](std::vector<uint8_t>& b) { put16(b, 56, 0); put16(b, 58, 3); }},
        {"descending key", [](std::vector<uint8_t>& b) { put16(b, 56, 0); put16(b, 58, 1); }},
        {"unknown type", [](std::vector<uint8_t>& b) { put32(b, 36, 99); }},
        {"bytes disagree", [](std::vector<uint8_t>& b) { put32(b, 44, 1234); }},
        {"offset before the table", [](std::vector<uint8_t>& b) { put64(b, 48, 8); }},
        {"offset unaligned", [](std::vector<uint8_t>& b) { put64(b, 48, 129); }},
        {"overlap", [](std::vector<uint8_t>& b) { put64(b, 72, 128); }},   // entry 1 starts inside entry 0's blob
    };
    for (const Mut& mu : muts) {
        auto b = make();
        mu.fn(b);
        HotManifest m;
        std::string err;
        const bool ok = parse(b, m, err);
        if (ok) std::printf("not refused: %s\n", mu.what);
        CHECK(!ok);
        CHECK(ok || !err.empty());
    }
    {   // truncation: every prefix of the file shorter than the last blob's end is refused or (a cut table) refused
        const auto b = make();
        for (size_t cut : {size_t(0), size_t(10), size_t(31), size_t(40), size_t(79), b.size() - 1}) {
            HotManifest m;
            std::string err;
            CHECK(!hot_manifest_parse(b.data(), cut, cut, m, err));
        }
        // a table-only prefix with the real file size passes the table check but a short file_size refuses the last blob
        HotManifest m;
        std::string err;
        CHECK(!hot_manifest_parse(b.data(), 80, b.size() - 1, m, err));
        CHECK(hot_manifest_parse(b.data(), 80, b.size(), m, err));
    }
    {   // load from disk (the table only is read)
        const auto b = make();
        const char* path = "hot_overlay_test.tmp.hov";
        std::FILE* f = std::fopen(path, "wb");
        CHECK(f != nullptr);
        if (f) { std::fwrite(b.data(), 1, b.size(), f); std::fclose(f); }
        HotManifest m;
        std::string err, line;
        CHECK(hot_manifest_load(path, m, err) && m.entries.size() == 2);
        CHECK(hot_overlay_startup(path, 48, 512, 2560, 640, line) && line.find("LOSSY") != std::string::npos && line.find("NOT wired") != std::string::npos);
        CHECK(!hot_overlay_startup(path, 48, 256, 2560, 640, line) && line.find("another geometry") != std::string::npos);
        CHECK(!hot_overlay_startup("no_such_file.hov", 48, 512, 2560, 640, line) && line.find("switch off") != std::string::npos);
        std::remove(path);
    }
    // selection, golden vector (3 layers x 6 experts), the same one tools/pancake/test_hot_overlay.py uses
    {
        const std::vector<uint64_t> c = {5, 0, 9, 9, 1, 0,   0, 0, 0, 0, 0, 0,   2, 2, 2, 7, 0, 2};
        const auto a = hot_select_per_layer(c, 3, 6, 2);
        const std::vector<std::pair<int, int>> wa = {{0, 2}, {0, 3}, {2, 0}, {2, 3}};
        CHECK(a == wa);
        const auto b = hot_select_budget(c, 3, 6, 10, 35);
        const std::vector<std::pair<int, int>> wb = {{0, 2}, {0, 3}, {2, 3}};
        CHECK(b == wb);
        CHECK(hot_select_budget(c, 3, 6, 10, 5).empty());
        CHECK(hot_select_per_layer(c, 3, 6, 0).empty());
        CHECK(hot_select_per_layer(std::vector<uint64_t>(3), 3, 6, 2).empty());   // too few counts
    }
    std::printf(g_fail == 0 ? "hot_overlay_test: ok\n" : "hot_overlay_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
