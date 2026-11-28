// LEADS.md Part W row B99: STRATA_PLE_ADMIT_GATHER (include/strata/program/ple_admit.hpp), host test with a fake PLE table.
//
// The whole-prompt gather must equal the concatenation of the per-chunk gathers, byte for byte, for every prompt length
// (all of 1..300, then a step sample up to 65536, and the edges around the chunk sizes) and every chunk plan
// (chunk_lengths).  The fake table's row is a pure function of its index (as the real table is, a row of the
// file); the row indices are a function of a token and the two before it (as ngram_rows is).  The per-chunk reference below
// is written apart from the header's walk (it reads the context from one array), so the check covers the chunk-boundary
// predecessors and the layout.
#include "strata/program/ple_admit.hpp"
#include "strata/program/prefill_plan.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// (v0.2.23 prefill_plan.hpp has no chunk_lengths: the walk Prefill::run_impl reads a segment in, full chunks then the rest)
static std::vector<int64_t> chunk_lengths(int64_t tokens, int64_t chunk) {
    std::vector<int64_t> out;
    if (tokens <= 0 || chunk <= 0) return out;
    for (int64_t c0 = 0; c0 < tokens; c0 += chunk) out.push_back(std::min(chunk, tokens - c0));
    return out;
}

using namespace strata::program;

static int checks = 0;
static void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

constexpr int HEADS = 16;
constexpr size_t ROW_B = 8;                              // the fake row: 8 bytes, a function of its index
constexpr size_t TOK_B = HEADS * ROW_B;                  // one token's rows

// the fake n-gram hash: a token and its two predecessors (oldest first) -> 16 row indices
static void fake_rows(const int32_t* tok, const int32_t* pv, uint32_t* out) {
    const uint64_t mix = (uint64_t) (uint32_t) tok[0] * 2654435761ull ^ (uint64_t) (uint32_t) pv[1] * 40503ull ^
                         (uint64_t) (uint32_t) pv[0] * 9973ull;
    for (int h = 0; h < HEADS; ++h) out[h] = (uint32_t) ((mix + (uint64_t) h * 7919ull) % 320001536ull);
}
// the fake table: row r -> 8 bytes (a row past the table is not asked for here)
static void fake_gather(const uint32_t* rows, int64_t T, uint8_t* dst) {
    for (int64_t i = 0; i < T * HEADS; ++i) {
        uint64_t v = (uint64_t) rows[i] * 0x9E3779B97F4A7C15ull + 1;
        std::memcpy(dst + (size_t) i * ROW_B, &v, ROW_B);
    }
}

// the reference: the per-chunk gather as prefill.cpp makes it, from one context array [prev0, tokens...]
static std::vector<uint8_t> per_chunk(const std::vector<int32_t>& tokens, const int32_t prev0[2], int64_t chunk) {
    const int64_t n = (int64_t) tokens.size();
    std::vector<int32_t> ctx = {prev0[0], prev0[1]};
    ctx.insert(ctx.end(), tokens.begin(), tokens.end());
    std::vector<uint8_t> all((size_t) n * TOK_B);
    int64_t c0 = 0;
    for (int64_t len : chunk_lengths(n, chunk)) {
        std::vector<uint32_t> rows((size_t) len * HEADS);
        for (int64_t t = 0; t < len; ++t) {
            const int64_t i = c0 + t;                    // predecessors of token i: ctx[i], ctx[i + 1]
            const int32_t pv[2] = {ctx[(size_t) i], ctx[(size_t) i + 1]};
            fake_rows(&tokens[(size_t) i], pv, rows.data() + t * HEADS);
        }
        std::vector<uint8_t> buf((size_t) len * TOK_B);  // this chunk's pinned buffer
        fake_gather(rows.data(), len, buf.data());
        std::memcpy(all.data() + (size_t) c0 * TOK_B, buf.data(), buf.size());
        c0 += len;
    }
    check(c0 == n, "the chunk plan covers the prompt");
    return all;
}

static std::vector<uint8_t> whole(const std::vector<int32_t>& tokens, const int32_t prev0[2], int64_t block, int64_t* blocks = nullptr,
                                  const std::atomic<bool>* stop = nullptr, bool* okp = nullptr) {
    std::vector<uint8_t> out(tokens.size() * TOK_B, 0xAB);
    std::vector<uint32_t> scratch;
    std::string err;
    int64_t last = 0, cnt = 0;
    const bool ok = ple_admit::gather_prompt(
        tokens.data(), (int64_t) tokens.size(), prev0, block, HEADS, TOK_B, out.data(), scratch, fake_rows,
        [](const uint32_t* r, int64_t T, uint8_t* dst, std::string&) { fake_gather(r, T, dst); return true; },
        [&](int64_t end) { check(end > last, "progress only moves forward"); last = end; ++cnt; }, err, stop);
    if (okp) *okp = ok;
    else check(ok && last == (int64_t) tokens.size(), "the walk finished and reported every token");
    if (blocks) *blocks = cnt;
    return out;
}

int main() {
    // ---- plan: off by default, the memory bound, the fallback
    const uint64_t cap = ple_admit::cap_bytes_from(nullptr);
    check(cap == (1024ull << 20), "default cap 1024 MiB");
    check(ple_admit::cap_bytes_from("") == cap && ple_admit::cap_bytes_from("0") == cap && ple_admit::cap_bytes_from("x") == cap &&
          ple_admit::cap_bytes_from("12x") == cap, "a bad cap value is the default");
    check(ple_admit::cap_bytes_from("256") == (256ull << 20), "cap from MiB");
    check(!ple_admit::env_on(nullptr) && !ple_admit::env_on("") && !ple_admit::env_on("0") && !ple_admit::env_on("true") &&
          ple_admit::env_on("1"), "switch convention");
    const uint64_t FP32 = 16 * 160 * 4, RAW = 16 * 90;
    check(FP32 == 10240 && RAW == 1440, "row widths");
    {
        const auto off = ple_admit::plan(false, 65536, FP32, cap);
        check(!off.use && off.bytes == 0 && !off.why.empty(), "off: no plan, a reason");
        const auto p64 = ple_admit::plan(true, 65536, FP32, cap);
        check(p64.use && p64.bytes == 65536ull * FP32 && p64.bytes == 671088640ull, "64K FP32: 640 MiB, used");
        const auto p128 = ple_admit::plan(true, 131072, FP32, cap);
        check(!p128.use && p128.bytes == 0 && p128.why.find("per chunk") != std::string::npos, "128K FP32: over the cap, per chunk, a log line");
        const auto raw128 = ple_admit::plan(true, 131072, RAW, cap);
        check(raw128.use && raw128.bytes == 131072ull * RAW, "128K raw IQ4_NL: 180 MiB, used");
        check(ple_admit::plan(true, 100, 1, 100).use, "exactly at the cap: used");
        check(!ple_admit::plan(true, 101, 1, 100).use, "one byte over the cap: refused");
        check(!ple_admit::plan(true, 0, FP32, cap).use && !ple_admit::plan(true, -5, FP32, cap).use, "no tokens: no plan");
        check(!ple_admit::plan(true, 10, FP32, cap, false).use, "mixed buffer formats: per chunk");
        check(!ple_admit::plan(true, INT64_MAX, FP32, UINT64_MAX).use, "an overflowing size is refused");
    }

    // ---- the property: whole-prompt gather == concatenation of per-chunk gathers
    std::vector<int64_t> lengths;
    for (int64_t n = 1; n <= 300; ++n) lengths.push_back(n);
    for (int64_t n = 301; n <= 65536; n += 997) lengths.push_back(n);
    for (int64_t e : {255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 4095, 4096, 4097, 8191, 8192, 8193, 10239, 10240, 10241, 16384,
                      16385, 32768, 32769, 65535, 65536})
        lengths.push_back(e);
    const int64_t chunks[] = {256, 300, 1000, 4096, 8192, 10240};
    uint32_t seed = 12345;
    auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
    int64_t compared = 0;
    for (int64_t n : lengths) {
        std::vector<int32_t> tokens((size_t) n);
        for (auto& t : tokens) t = (int32_t) (rnd() % 248320);   // token ids in the vocabulary range
        if (n > 5) { tokens[(size_t) n / 2] = 248044; tokens[0] = 0; }                      // an EOS and a token id 0
        const int32_t prevs[3][2] = {{-1, -1}, {248044, 17}, {5, 6}};                      // a fresh session, after an EOS, a continued one
        const int32_t* prev0 = prevs[rnd() % 3];
        const std::vector<uint8_t> single = whole(tokens, prev0, n);                        // ONE gather call for the prompt
        for (int64_t c : chunks) {
            const std::vector<uint8_t> want = per_chunk(tokens, prev0, c);
            int64_t blocks = 0;
            const std::vector<uint8_t> got = whole(tokens, prev0, c, &blocks);              // admission: block = the chunk
            check(blocks == (int64_t) chunk_lengths(n, c).size(), "one block per chunk");
            check(got.size() == want.size() && std::memcmp(got.data(), want.data(), want.size()) == 0, "block walk == per-chunk gathers");
            check(single.size() == want.size() && std::memcmp(single.data(), want.data(), want.size()) == 0, "one whole call == per-chunk gathers");
            ++compared;
        }
    }
    check(compared >= 6 * 330, "the sample is large");

    // ---- copy_chunk: a chunk's slice out of the whole buffer, in slices, equals the per-chunk buffer
    {
        std::vector<int32_t> tokens(5000);
        for (auto& t : tokens) t = (int32_t) (rnd() % 100000);
        const int32_t prev0[2] = {-1, -1};
        const auto all = whole(tokens, prev0, 1024);
        for (int64_t c0 = 0; c0 < 5000; c0 += 1024) {
            const int64_t T = std::min<int64_t>(1024, 5000 - c0);
            std::vector<uint8_t> buf((size_t) 1024 * TOK_B, 0);
            for (int64_t a = 0; a < T; a += 256) ple_admit::copy_chunk(all.data(), c0, a, std::min<int64_t>(a + 256, T), TOK_B, buf.data());
            check(std::memcmp(buf.data(), all.data() + (size_t) c0 * TOK_B, (size_t) T * TOK_B) == 0, "chunk copy in slices == the whole buffer's rows");
            ple_admit::copy_chunk(all.data(), c0, 5, 5, TOK_B, buf.data());   // an empty range copies nothing
        }
    }

    // ---- the engine hands int64 tokens (Prefill::run_impl): the same rows as the int32 walk
    {
        std::vector<int32_t> t32(777);
        for (auto& t : t32) t = (int32_t) (rnd() % 248320);
        const std::vector<int64_t> t64(t32.begin(), t32.end());
        const int32_t prev0[2] = {-1, 3};
        std::vector<uint8_t> out(t32.size() * TOK_B);
        std::vector<uint32_t> scratch;
        std::string err;
        check(ple_admit::gather_prompt(t64.data(), 777, prev0, 256, HEADS, TOK_B, out.data(), scratch, fake_rows,
                                       [](const uint32_t* r, int64_t T, uint8_t* dst, std::string&) { fake_gather(r, T, dst); return true; },
                                       [](int64_t) {}, err), "int64 walk");
        const auto want = per_chunk(t32, prev0, 256);
        check(std::memcmp(out.data(), want.data(), want.size()) == 0, "int64 tokens: the same rows");
    }

    // ---- errors and stop: a failed block ends the walk with its message; a stop flag ends it between blocks
    {
        std::vector<int32_t> tokens(3000, 7);
        const int32_t prev0[2] = {-1, -1};
        std::vector<uint8_t> out(tokens.size() * TOK_B);
        std::vector<uint32_t> scratch;
        std::string err;
        int64_t done = 0;
        int calls = 0;
        const bool ok = ple_admit::gather_prompt(
            tokens.data(), 3000, prev0, 1000, HEADS, TOK_B, out.data(), scratch, fake_rows,
            [&](const uint32_t*, int64_t, uint8_t*, std::string& e) { if (++calls == 2) { e = "read failed"; return false; } return true; },
            [&](int64_t end) { done = end; }, err);
        check(!ok && err == "read failed" && done == 1000, "a gather error ends the walk after the blocks before it");
        std::atomic<bool> stop{true};
        bool okp = true;
        whole(tokens, prev0, 1000, nullptr, &stop, &okp);
        check(!okp, "a stop flag set before the walk gathers nothing");
        check(ple_admit::gather_prompt(tokens.data(), 0, prev0, 1000, HEADS, TOK_B, out.data(), scratch, fake_rows,
                                       [](const uint32_t*, int64_t, uint8_t*, std::string&) { return true; }, [](int64_t) {}, err),
              "an empty prompt is a success with nothing gathered");
    }
    std::printf("ple_admit_test: %d checks passed (%lld prompt x chunk-plan pairs bit-identical)\n", checks, (long long) compared);
    return 0;
}
