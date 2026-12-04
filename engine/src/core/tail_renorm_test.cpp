// src/core/tail_renorm_test.cpp - CPU tests of the STRATA_ROUTE_TAIL_RENORM rule: renormalize_tail_skipped_weights (device_hits_plan.hpp, the host twin of
// kernels::route_tail_renorm) against an independent oracle, exhaustively on small windows and on 4000 random 512-expert / top-10 windows, plus the mode
// decision and the log text (tail_renorm.hpp).  No GPU.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#include "strata/core/tail_renorm.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { if (fails < 20) std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

using namespace strata::core;

// The definition, written the plain way: expert e (not resident) is skipped iff NO token of the window routes it at a rank below R.
static bool oracle_skipped(const std::vector<int32_t>& ids, const std::vector<int32_t>& res, int n_tok, int k, int ne, int R, int t, int r) {
    const int32_t e = ids[(size_t) t * k + r];
    if (e < 0 || e >= ne || res[(size_t) e] >= 0) return false;
    for (int u = 0; u < n_tok; ++u)
        for (int q = 0; q < k; ++q)
            if (ids[(size_t) u * k + q] == e && q < R) return false;
    return true;
}

// One window: apply the rule, check every property against the oracle.  Returns the number of rows that had a skipped entry.
static int check_window(const std::vector<int32_t>& ids, const std::vector<float>& w0, const std::vector<int32_t>& res, int n_tok, int k, int ne, int R) {
    std::vector<float> w = w0;
    renormalize_tail_skipped_weights(ids.data(), w.data(), res.data(), n_tok, k, ne, R);
    int rows_hit = 0;
    for (int t = 0; t < n_tok; ++t) {
        float orig = 0.0f, kept = 0.0f;
        bool any_skip = false;
        for (int r = 0; r < k; ++r) {
            const float x = w0[(size_t) t * k + r];
            orig += x;
            const bool sk = oracle_skipped(ids, res, n_tok, k, ne, R, t, r);
            any_skip |= sk;
            if (!sk) kept += x;
            if (r < R) CHECK(!sk);   // ranks below R are never skipped
        }
        for (int r = 0; r < k; ++r) {
            const float a = w[(size_t) t * k + r], b = w0[(size_t) t * k + r];
            CHECK(std::isfinite(a));
            if (!any_skip || !(kept > 0.0f) || !(kept < orig)) { CHECK(std::memcmp(&a, &b, sizeof a) == 0); continue; }   // untouched row: bitwise as routed
            if (oracle_skipped(ids, res, n_tok, k, ne, R, t, r)) CHECK(a == 0.0f);
            else CHECK(a >= b);   // survivors only grow
        }
        if (any_skip && kept > 0.0f && kept < orig) {
            ++rows_hit;
            float sum = 0.0f;
            for (int r = 0; r < k; ++r) sum += w[(size_t) t * k + r];
            CHECK(std::fabs(sum - orig) <= 1e-5f * orig + 1e-30f);   // the row's routed weight is preserved
            // survivors keep their order (one common factor)
            for (int r = 1; r < k; ++r) {
                if (oracle_skipped(ids, res, n_tok, k, ne, R, t, r) || oracle_skipped(ids, res, n_tok, k, ne, R, t, r - 1)) continue;
                const float p0 = w0[(size_t) t * k + r - 1], p1 = w0[(size_t) t * k + r];
                if (p0 >= p1) CHECK(w[(size_t) t * k + r - 1] >= w[(size_t) t * k + r]);
            }
        }
    }
    return rows_hit;
}

int main() {
    // env parse and the mode decision
    CHECK(!route_tail_renorm_env_on(nullptr) && !route_tail_renorm_env_on("0") && route_tail_renorm_env_on("1"));
    CHECK(tail_renorm_mode(false, 7, false) == TailRenormMode::Off);
    CHECK(tail_renorm_mode(false, 0, true) == TailRenormMode::Off);
    CHECK(tail_renorm_mode(true, 0, false) == TailRenormMode::NoSkip);
    CHECK(tail_renorm_mode(true, 7, true) == TailRenormMode::RouteFast);
    CHECK(tail_renorm_mode(true, 4, false) == TailRenormMode::On);
    CHECK(tail_renorm_startup_text(TailRenormMode::Off) == nullptr);
    CHECK(std::strstr(tail_renorm_startup_text(TailRenormMode::On), "STRATA_ROUTE_TAIL_RENORM=1 is ON (LOSSY)") != nullptr);
    CHECK(std::strstr(tail_renorm_startup_text(TailRenormMode::NoSkip), "no effect") != nullptr);
    CHECK(std::strstr(tail_renorm_startup_text(TailRenormMode::RouteFast), "NOT taken") != nullptr);

    // rank 0 / empty window: a no-op, bitwise
    {
        std::vector<int32_t> res(8, -1), ids = {0, 1, 2, 3, 4, 5};
        std::vector<float> w = {0.4f, 0.3f, 0.1f, 0.1f, 0.05f, 0.05f}, w0 = w;
        renormalize_tail_skipped_weights(ids.data(), w.data(), res.data(), 1, 6, 8, 0);
        CHECK(std::memcmp(w.data(), w0.data(), sizeof(float) * w.size()) == 0);
        renormalize_tail_skipped_weights(ids.data(), w.data(), res.data(), 0, 6, 8, 3);
        CHECK(std::memcmp(w.data(), w0.data(), sizeof(float) * w.size()) == 0);
    }
    // zero weights (nothing to scale): no NaN, no change
    {
        std::vector<int32_t> res(8, -1), ids = {0, 1, 2, 3};
        std::vector<float> w(4, 0.0f);
        renormalize_tail_skipped_weights(ids.data(), w.data(), res.data(), 1, 4, 8, 2);
        for (float x : w) CHECK(x == 0.0f);
    }

    // exhaustive: k = 3, 2 tokens, ids drawn without repeat inside a row from 4 experts, every residency mask, ranks 1..3
    long n_exh = 0, rows_exh = 0;
    {
        const int k = 3, ne = 4;
        std::vector<std::vector<int32_t>> rowsets;
        for (int a = 0; a < ne; ++a) for (int b = 0; b < ne; ++b) for (int c = 0; c < ne; ++c)
            if (a != b && a != c && b != c) rowsets.push_back({a, b, c});
        const float wrow[3] = {0.5f, 0.3f, 0.2f};
        for (size_t i = 0; i < rowsets.size(); ++i) for (size_t j = 0; j < rowsets.size(); ++j)
            for (int mask = 0; mask < (1 << ne); ++mask) for (int R = 1; R <= 3; ++R) {
                std::vector<int32_t> ids, res(ne, -1);
                for (int x : rowsets[i]) ids.push_back(x);
                for (int x : rowsets[j]) ids.push_back(x);
                for (int e = 0; e < ne; ++e) if (mask >> e & 1) res[(size_t) e] = e;
                std::vector<float> w0 = {wrow[0], wrow[1], wrow[2], wrow[0], wrow[1], wrow[2]};
                rows_exh += check_window(ids, w0, res, 2, k, ne, R);
                ++n_exh;
            }
    }
    CHECK(n_exh == 24L * 24 * 16 * 3);
    CHECK(rows_exh > 0);   // the cases do reach the renormalising branch

    // random: 512 experts, top-10 (distinct inside a row), 1..12 tokens, resident share 0..95 %, ranks 1..9, softmax-like descending weights summing to 1
    std::mt19937 rng(20261204);
    long rows_rnd = 0;
    for (int it = 0; it < 4000; ++it) {
        const int k = 10, ne = 512;
        const int n_tok = 1 + (int) (rng() % 12);
        const int R = 1 + (int) (rng() % 9);
        const double pres = (double) (rng() % 96) / 100.0;
        std::vector<int32_t> res(ne, -1), ids((size_t) n_tok * k);
        std::vector<float> w((size_t) n_tok * k);
        for (int e = 0; e < ne; ++e) if ((double) (rng() % 1000) / 1000.0 < pres) res[(size_t) e] = e % 64;
        const int pool = (it % 3 == 0) ? 24 : ne;   // a tight pool makes tokens share experts across rows
        for (int t = 0; t < n_tok; ++t) {
            std::vector<int32_t> row;
            while ((int) row.size() < k) {
                const int32_t e = (int32_t) (rng() % (unsigned) pool);
                bool dup = false;
                for (int x : row) dup |= x == e;
                if (!dup) row.push_back(e);
            }
            double s = 0.0, v[10];
            for (int r = 0; r < k; ++r) { v[r] = std::exp(-(double) r * (0.2 + (double) (rng() % 100) / 100.0)) * (0.5 + (double) (rng() % 100) / 200.0); s += v[r]; }
            double acc = 0.0;
            for (int r = 0; r < k; ++r) { ids[(size_t) t * k + r] = row[(size_t) r]; w[(size_t) t * k + r] = (float) (v[r] / s); acc += w[(size_t) t * k + r]; }
            CHECK(std::fabs(acc - 1.0) < 1e-5);
        }
        rows_rnd += check_window(ids, w, res, n_tok, k, ne, R);
    }
    CHECK(rows_rnd > 1000);   // many random windows do skip something

    if (fails == 0) std::printf("tail_renorm_test: ok (%ld exhaustive windows, %ld rows renormalised; 4000 random windows, %ld rows)\n", n_exh, rows_exh, rows_rnd);
    return fails == 0 ? 0 : 1;
}
