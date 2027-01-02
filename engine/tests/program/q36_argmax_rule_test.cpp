// The greedy pick's rule (include/strata/qwen35/argmax_rule.hpp) on rows with and without a usable value.  The walk below is k_argmax's
// (src/qwen35/q36_engine.cu): stage 1 gives every block a stride of the row, stage 2 reads the blocks' partials, each folds its threads in halves.  No GPU.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

#include "strata/qwen35/argmax_rule.hpp"

using strata::qwen35::argmax_wins;
using strata::qwen35::kArgmaxStart;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

static constexpr int kThreads = 256, kBlocks = 128;   // the engine's kThreads and kArgBlocks
static constexpr float kInf = std::numeric_limits<float>::infinity();
static constexpr float kNan = std::numeric_limits<float>::quiet_NaN();

struct Best { float v = -kInf; int32_t id = kArgmaxStart; };

static Best fold(std::vector<Best> b) {
    for (int s = kThreads / 2; s > 0; s >>= 1)
        for (int t = 0; t < s; ++t)
            if (argmax_wins(b[t + s].v, b[t + s].id, b[t].v, b[t].id)) b[t] = b[t + s];
    return b[0];
}

static int32_t pick(const std::vector<float>& x) {
    const int n = (int) x.size();
    std::vector<Best> part(kBlocks);
    for (int b = 0; b < kBlocks; ++b) {
        std::vector<Best> th(kThreads);
        for (int t = 0; t < kThreads; ++t)
            for (int i = b * kThreads + t; i < n; i += kBlocks * kThreads)
                if (x[i] > th[t].v) th[t] = {x[i], i};
        part[b] = fold(th);
    }
    std::vector<Best> th(kThreads);
    for (int t = 0; t < kThreads; ++t)
        for (int i = t; i < kBlocks; i += kThreads)
            if (argmax_wins(part[i].v, part[i].id, th[t].v, th[t].id)) th[t] = part[i];
    return fold(th).id;
}

int main() {
    for (const int n : {8, 4096, 32768, 100000, 248320}) {   // a tiny row, draft subsets, and rows longer than one pass of the grid
        // no usable value: always the start id, a token of the vocabulary
        std::vector<float> mixed((size_t) n, kNan);
        for (int i = 1; i < n; i += 3) mixed[(size_t) i] = -kInf;
        for (const auto& x : {std::vector<float>((size_t) n, kNan), std::vector<float>((size_t) n, -kInf), mixed}) {
            CHECK(pick(x) == kArgmaxStart);
            CHECK(pick(x) >= 0 && pick(x) < n);
        }
        // one usable value, the lowest float included, wins wherever it is
        for (const float bad : {kNan, -kInf})
            for (const int at : {0, 1, n / 2, n - 1})
                for (const float v : {std::numeric_limits<float>::lowest(), -3.0f, 0.0f, 7.0f}) {
                    std::vector<float> x((size_t) n, bad);
                    x[(size_t) at] = v;
                    CHECK(pick(x) == at);
                }
        // all equal: the lowest id
        CHECK(pick(std::vector<float>((size_t) n, -1.5f)) == 0);
        // an ordinary row, with and without a tie for the largest value: the plain loop's pick
        std::vector<float> x((size_t) n);
        uint32_t r = 12345;
        for (float& v : x) { r = r * 1664525u + 1013904223u; v = (float) (r >> 20) / 64.0f - 40.0f; }
        int32_t ref = 0;
        for (int i = 1; i < n; ++i) if (x[(size_t) i] > x[(size_t) ref]) ref = i;
        CHECK(pick(x) == ref);
        x[(size_t) (n - 1)] = x[(size_t) (n / 3)] = 99.0f;
        CHECK(pick(x) == n / 3);
    }
    if (failed) { std::fprintf(stderr, "q36_argmax_rule_test: %d failed\n", failed); return 1; }
    std::printf("q36_argmax_rule_test: ok\n");
    return 0;
}
