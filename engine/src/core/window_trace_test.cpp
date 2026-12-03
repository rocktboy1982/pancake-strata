// src/core/window_trace_test.cpp - host test of the window trace (item 64) and its norms record (STRATA_WINDOW_TRACE_NORMS, record 6):
// a window written with STRATA_WINDOW_TRACE holds its window record, then its layer record, then that layer's norms record, byte for byte;
// a dropped window leaves nothing; with the switch unset nothing is opened.  No model, no GPU.
#include "strata/core/window_trace.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

static void set_env(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    if (v[0] == '\0') unsetenv(k); else setenv(k, v, 1);
#endif
}

static std::vector<uint8_t> slurp(const std::string& p) {
    std::vector<uint8_t> b;
    if (std::FILE* f = std::fopen(p.c_str(), "rb")) {
        uint8_t buf[4096];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) b.insert(b.end(), buf, buf + n);
        std::fclose(f);
    }
    return b;
}

int main() {
    const std::string path = std::string(std::getenv("TEMP") != nullptr ? std::getenv("TEMP") : "/tmp") + "/strata_window_trace_test.stwt";
    // off: nothing opens
    set_env("STRATA_WINDOW_TRACE", "");
    {
        strata::core::WindowTrace t;
        t.open(4, 8, 2);
        CHECK(!t.on());
        const float v[2] = {1.f, 2.f};
        t.norms(0, 1, v);   // no-op when off
        t.commit(1, 0, 0);
    }
    set_env("STRATA_WINDOW_TRACE", path.c_str());
    {
        strata::core::WindowTrace t;
        t.open(4, 8, 2);   // n_layers 4, n_expert 8, k 2
        CHECK(t.on());
        const int32_t ids[4] = {3, 5, 1, 7};      // 2 tokens x k 2
        const int32_t kind[4] = {-1, 0, -1, 1};
        const float w[4] = {0.6f, 0.4f, 0.7f, 0.3f};
        const float nrm[4] = {2.5f, NAN, 4.0f, NAN};
        t.layer(2, 2, ids, kind, w);
        t.norms(2, 2, nrm);
        t.commit(2, 1, 100);
        // a dropped window leaves no record
        t.layer(1, 2, ids, kind, nullptr);
        t.norms(1, 2, nrm);
        t.drop();
        t.commit(2, 0, 200);   // nothing buffered: nothing written
    }
    const std::vector<uint8_t> b = slurp(path);
    // header "STWT" + 4 x u32 = 20 bytes; window record 4 + 8 + 4 = 16; layer record 4 + 4 * 3 + 4 * 4 = 32; norms record 4 + 4 * 4 = 20
    CHECK(b.size() == 20 + 16 + 32 + 20);
    if (b.size() == 20 + 16 + 32 + 20) {
        CHECK(std::memcmp(b.data(), "STWT", 4) == 0);
        const uint8_t* w = b.data() + 20;
        CHECK(w[0] == 2 && w[1] == 2 && w[2] == 1);          // window: rows 2, accepted 1
        int64_t pos;
        std::memcpy(&pos, w + 4, 8);
        CHECK(pos == 100);
        const uint8_t* l = w + 16;
        CHECK(l[0] == 1 && l[1] == 2 && l[2] == 2 && l[3] == 1);   // layer 2, 2 tokens, weights present
        const uint8_t* n = l + 32;
        CHECK(n[0] == 6 && n[1] == 2 && n[2] == 2 && n[3] == 0);   // norms: layer 2, 2 tokens
        float v[4];
        std::memcpy(v, n + 4, 16);
        CHECK(v[0] == 2.5f && std::isnan(v[1]) && v[2] == 4.0f && std::isnan(v[3]));
    }
    std::remove(path.c_str());
    // STRATA_WINDOW_TRACE_TIMING=1 (MOD_PLAN B4): the window record carries flags bit0 and 3 more f32 (wait, pool, run ms); a commit without timing
    // is the plain record, and with the switch unset a timing argument is ignored (the file is byte-identical to the old format)
    set_env("STRATA_WINDOW_TRACE", path.c_str());
    set_env("STRATA_WINDOW_TRACE_TIMING", "1");
    {
        strata::core::WindowTrace t;
        t.open(4, 8, 2);
        CHECK(t.on() && t.timing_on());
        const int32_t ids[4] = {3, 5, 1, 7};
        const int32_t kind[4] = {-1, 0, -1, 1};
        const float tm[3] = {12.5f, 3.25f, 18.0f};
        t.layer(0, 2, ids, kind, nullptr);
        t.commit(2, 1, 300, tm);
        t.layer(0, 2, ids, kind, nullptr);
        t.commit(2, 0, 301);   // no timing given: a plain record
    }
    set_env("STRATA_WINDOW_TRACE_TIMING", "");
    const std::vector<uint8_t> c = slurp(path);
    // 20 + (window 16 + 12 timing + layer 4 + 12) + (window 16 + layer 4 + 12)
    CHECK(c.size() == 20 + (28 + 16) + (16 + 16));
    if (c.size() == 20 + (28 + 16) + (16 + 16)) {
        const uint8_t* w = c.data() + 20;
        CHECK(w[0] == 2 && w[1] == 2 && w[2] == 1 && w[3] == 1);
        float v[3];
        std::memcpy(v, w + 16, 12);
        CHECK(v[0] == 12.5f && v[1] == 3.25f && v[2] == 18.0f);
        CHECK(w[28] == 1 && w[29] == 0);                       // the layer record follows the 12 timing bytes
        const uint8_t* w2 = w + 28 + 16;
        CHECK(w2[0] == 2 && w2[3] == 0 && w2[16] == 1);        // plain window record, its layer right after the 16 bytes
    }
    std::remove(path.c_str());
    set_env("STRATA_WINDOW_TRACE", path.c_str());
    {
        strata::core::WindowTrace t;   // the switch is unset: a timing argument is ignored
        t.open(4, 8, 2);
        CHECK(t.on() && !t.timing_on());
        const int32_t ids[4] = {3, 5, 1, 7};
        const float tm[3] = {1.f, 2.f, 3.f};
        t.layer(0, 2, ids, nullptr, nullptr);
        t.commit(2, 1, 5, tm);
    }
    CHECK(slurp(path).size() == 20 + 16 + 16);
    std::remove(path.c_str());
    if (g_fail == 0) std::printf("window_trace_test: all checks passed\n");
    return g_fail == 0 ? 0 : 1;
}
