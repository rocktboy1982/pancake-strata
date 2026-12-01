// xr_reduce_test: the host reduction of STRATA_CPU_REDUCE_MISS (include/strata/core/xr_reduce.hpp, LEADS.md X16) against the plain combine's arithmetic.
// For random rows, weights and GPU plans: (the GPU rows weighted and added in order) + (the host sum of the CPU rows) equals the plain combine
// sum_j w_j * row_j within float rounding (the sum order differs, so not bitwise); a token with no CPU row has a zero sum; a plan entry out of range is
// ignored; the GPU rows are never read for the sum.  CPU only, no model.
#include "strata/core/xr_reduce.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    const int K = 10;
    const int64_t N = 96;
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
    for (int trial = 0; trial < 200; ++trial) {
        const int n = 1 + (int) (rng() % 8);
        std::vector<float> w((size_t) n * K), y((size_t) n * K * N), hit((size_t) n * K * N), out((size_t) n * N, -7.0f);
        for (auto& v : w) v = uf(rng);
        for (auto& v : y) v = uf(rng);
        for (auto& v : hit) v = uf(rng);
        std::vector<int32_t> dst;
        std::vector<char> is_gpu((size_t) n * K, 0);
        for (int r = 0; r < n * K; ++r)
            if (rng() % 3 == 0) { dst.push_back(r); is_gpu[(size_t) r] = 1; }
        if (trial % 10 == 0) { dst.push_back(-1); dst.push_back(n * K + 5); }   // out of range: ignored
        // the GPU rows of y hold garbage that must not reach the sum
        for (int r = 0; r < n * K; ++r)
            if (is_gpu[(size_t) r]) for (int64_t c = 0; c < N; ++c) y[(size_t) r * N + c] = 1e30f;
        int64_t want_cpu = 0;
        for (char g : is_gpu) want_cpu += g ? 0 : 1;
        const int64_t got_cpu = strata::core::xr_reduce_group(w.data(), y.data(), dst.data(), (int32_t) dst.size(), K, N, n, out.data());
        CHECK(got_cpu == want_cpu);
        for (int t = 0; t < n; ++t) {
            bool any_cpu = false;
            for (int e = 0; e < K; ++e) any_cpu = any_cpu || !is_gpu[(size_t) (t * K + e)];
            for (int64_t c = 0; c < N; ++c) {
                // the plain combine of the same token: sum over e of w_e * (GPU row ? hit : cpu row), the CPU rows with their true values
                double plain = 0.0, mag = 0.0;
                float gpu_part = 0.0f;
                for (int e = 0; e < K; ++e) {
                    const size_t r = (size_t) (t * K + e);
                    if (is_gpu[r]) {
                        const double term = (double) w[r] * hit[r * N + c];
                        plain += term; mag += std::fabs(term);
                        gpu_part = std::fma(hit[r * N + c], w[r], gpu_part);
                    }
                }
                // rebuild the CPU rows' true values from a clean copy: y of a CPU row was never touched
                for (int e = 0; e < K; ++e) {
                    const size_t r = (size_t) (t * K + e);
                    if (!is_gpu[r]) { const double term = (double) w[r] * y[r * N + c]; plain += term; mag += std::fabs(term); }
                }
                const float combined = gpu_part + out[(size_t) t * N + c];
                CHECK(std::fabs((double) combined - plain) <= 1e-5 * (mag + 1.0));
                if (!any_cpu) CHECK(out[(size_t) t * N + c] == 0.0f);
            }
        }
    }
    if (failed) { std::fprintf(stderr, "xr_reduce_test: %d failure(s)\n", failed); return 1; }
    std::printf("xr_reduce_test: ok\n");
    return 0;
}
