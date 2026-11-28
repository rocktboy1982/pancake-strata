// src/core/dflash2_select_test.cpp - X20 (Andgihat 2f7fc48aa4): df2_select against a CPU reference, synthetic data, no model.
//
// STRATA_DF2_VITERBI unset: the greedy selector (the best candidate of each step, given the one before) must match its
// CPU form.  STRATA_DF2_VITERBI=1: the trellis (the globally best path through the 16 candidates of each of 1..8 rows) must
// match the CPU dynamic program.  Float sums on the card run in another order than the CPU's double sums, so a pick
// that differs is accepted only when its path scores within 1e-3 of the CPU's best (a near-tie), and the printed
// "tie-accepted" count says how often that happened.  Both bf16 and Q4 codebooks, many seeds.
//
//   dflash2_select_test        exit 0: all cases agree; 77: no GPU
#include "strata/kernels/dflash2.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
constexpr int R = 256, K = k::kDf2TopK, V = 512;

uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
float from_bf16(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
float half_to_float(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float f = e == 0 ? std::ldexp((float) m, -24) : e == 31 ? INFINITY : std::ldexp((float) (m | 1024), (int) e - 25);
    return s ? -f : f;
}
uint16_t float_to_half(float f) {   // for small positive scales only
    int e;
    const float m = std::frexp(f, &e);   // f = m * 2^e, m in [0.5, 1)
    const int he = e + 14;
    if (he <= 0 || he >= 31) return 0;
    const int mant = (int) std::lround((m * 2.0f - 1.0f) * 1024.0f);
    return (uint16_t) ((he << 10) + mant);
}

struct Case {
    bool q4;
    int rows;
    std::vector<float> hp, unary;
    std::vector<int32_t> tok;
    std::vector<uint8_t> pred, succ;   // raw bytes: bf16 rows (R * 2 each) or Q4_0 rows (R / 32 * 18 each)
    int anchor;
};

// the codebook row `t`, element i, as the kernels read it
float cb_at(const std::vector<uint8_t>& cb, bool q4, int t, int i) {
    if (!q4) {
        uint16_t h;
        std::memcpy(&h, cb.data() + ((size_t) t * R + i) * 2, 2);
        return from_bf16(h);
    }
    const uint8_t* blk = cb.data() + (size_t) t * (R / 32 * 18) + (size_t) (i >> 5) * 18;
    uint16_t d16;
    std::memcpy(&d16, blk, 2);
    const int j = i & 31, byte = blk[2 + (j & 15)];
    return (float) ((j < 16 ? (byte & 15) : (byte >> 4)) - 8) * half_to_float(d16);
}

// score of choosing candidate j at row i after token `prev`: unary + sum_e succ[t][e] * (pred[prev][e] * hp[i][e])
double trans(const Case& c, int i, int prev, int j) {
    const int t = c.tok[(size_t) i * K + j];
    double acc = 0.0;
    for (int e = 0; e < R; ++e)
        acc += (double) cb_at(c.succ, c.q4, t, e) * ((double) cb_at(c.pred, c.q4, prev, e) * c.hp[(size_t) i * R + e]);
    return c.unary[(size_t) i * K + j] + acc;
}

double path_score(const Case& c, const std::vector<int>& path) {   // path[i] = candidate index at row i
    double tot = 0.0;
    int prev = c.anchor;
    for (int i = 0; i < c.rows; ++i) {
        tot += trans(c, i, prev, path[i]);
        prev = c.tok[(size_t) i * K + path[i]];
    }
    return tot;
}

std::vector<int> viterbi_cpu(const Case& c, double* best) {
    std::vector<std::vector<double>> v(c.rows, std::vector<double>(K, -1e300));
    std::vector<std::vector<int>> bp(c.rows, std::vector<int>(K, 0));
    for (int j = 0; j < K; ++j) v[0][j] = trans(c, 0, c.anchor, j);
    for (int i = 1; i < c.rows; ++i)
        for (int p = 0; p < K; ++p)
            for (int j = 0; j < K; ++j) {
                const double s = v[i - 1][p] + trans(c, i, c.tok[(size_t) (i - 1) * K + p], j);
                if (s > v[i][j]) { v[i][j] = s; bp[i][j] = p; }
            }
    int e = 0;
    for (int j = 1; j < K; ++j)
        if (v[c.rows - 1][j] > v[c.rows - 1][e]) e = j;
    *best = v[c.rows - 1][e];
    std::vector<int> path(c.rows);
    path[c.rows - 1] = e;
    for (int i = c.rows - 1; i >= 1; --i) path[i - 1] = bp[i][path[i]];
    return path;
}

std::vector<int> greedy_cpu(const Case& c) {
    std::vector<int> path(c.rows);
    int prev = c.anchor;
    for (int i = 0; i < c.rows; ++i) {
        int bj = 0;
        double bv = trans(c, i, prev, 0);
        for (int j = 1; j < K; ++j) {
            const double s = trans(c, i, prev, j);
            if (s > bv) { bv = s; bj = j; }
        }
        path[i] = bj;
        prev = c.tok[(size_t) i * K + bj];
    }
    return path;
}

template <typename T> T* upload(const std::vector<T>& h) {
    T* d = nullptr;
    if (cudaMalloc((void**) &d, h.size() * sizeof(T) + 16) != cudaSuccess) std::exit(2);
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("dflash2_select_test: no GPU, skipped\n");
        return 77;
    }
    const char* ev = std::getenv("STRATA_DF2_VITERBI");
    const bool viterbi = ev != nullptr && ev[0] == '1';
    std::mt19937 rng(20261129);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    int bad = 0, tie = 0, n = 0, differs_from_greedy = 0;
    for (int q4 = 0; q4 < 2; ++q4)
        for (int rows = 1; rows <= 8; ++rows)
            for (int seed = 0; seed < 6; ++seed) {
                Case c;
                c.q4 = q4 != 0;
                c.rows = rows;
                c.hp.resize((size_t) rows * R);
                for (float& x : c.hp) x = 3.0f * nd(rng);
                c.unary.resize((size_t) rows * K);
                for (float& x : c.unary) x = 2.0f * nd(rng);
                c.tok.resize((size_t) rows * K);
                for (int32_t& t : c.tok) t = (int32_t) (rng() % V);
                c.anchor = (int) (rng() % V);
                const size_t row_bytes = c.q4 ? (size_t) (R / 32 * 18) : (size_t) R * 2;
                c.pred.resize((size_t) V * row_bytes);
                c.succ.resize((size_t) V * row_bytes);
                for (auto* cb : {&c.pred, &c.succ}) {
                    for (int t = 0; t < V; ++t) {
                        uint8_t* row = cb->data() + (size_t) t * row_bytes;
                        if (!c.q4) {
                            for (int e = 0; e < R; ++e) {
                                const uint16_t h = to_bf16(0.25f * nd(rng));
                                std::memcpy(row + (size_t) e * 2, &h, 2);
                            }
                        } else {
                            for (int b = 0; b < R / 32; ++b) {
                                const uint16_t d = float_to_half(0.03f + 0.01f * (float) (rng() % 4));
                                std::memcpy(row + (size_t) b * 18, &d, 2);
                                for (int i = 0; i < 16; ++i) row[(size_t) b * 18 + 2 + i] = (uint8_t) (rng() & 0xff);
                            }
                        }
                    }
                }
                float* d_hp = upload(c.hp);
                float* d_un = upload(c.unary);
                int32_t* d_tok = upload(c.tok);
                uint16_t* d_pred = reinterpret_cast<uint16_t*>(upload(c.pred));
                uint16_t* d_succ = reinterpret_cast<uint16_t*>(upload(c.succ));
                int32_t* d_anchor = upload(std::vector<int32_t>{c.anchor});
                int32_t* d_out = upload(std::vector<int32_t>(64, -7));
                float* d_prob = upload(std::vector<float>(64, -1.0f));
                k::df2_select(d_hp, d_un, d_tok, d_pred, d_succ, R, rows, d_anchor, d_out, d_prob, nullptr, c.q4);
                cudaDeviceSynchronize();
                std::vector<int32_t> out(rows);
                cudaMemcpy(out.data(), d_out, rows * 4, cudaMemcpyDeviceToHost);
                std::vector<float> prob(rows);
                cudaMemcpy(prob.data(), d_prob, rows * 4, cudaMemcpyDeviceToHost);
                // the card's path as candidate indices (the first candidate carrying each picked token)
                std::vector<int> gp(rows, -1);
                for (int i = 0; i < rows; ++i)
                    for (int j = 0; j < K; ++j)
                        if (c.tok[(size_t) i * K + j] == out[i]) { gp[i] = j; break; }
                ++n;
                bool ok = true;
                for (int i = 0; i < rows; ++i)
                    if (gp[i] < 0 || !(prob[i] > 0.0f && prob[i] <= 1.0f)) ok = false;
                if (ok) {
                    double best = 0.0;
                    std::vector<int> ref;
                    if (viterbi) {
                        ref = viterbi_cpu(c, &best);
                        const std::vector<int> g = greedy_cpu(c);   // does the trellis pick anything the greedy walk would not? (the test must be able to tell)
                        for (int i = 0; i < rows; ++i)
                            if (c.tok[(size_t) i * K + g[i]] != c.tok[(size_t) i * K + ref[i]]) { ++differs_from_greedy; break; }
                    } else { ref = greedy_cpu(c); best = path_score(c, ref); }
                    bool same = true;
                    for (int i = 0; i < rows; ++i) same = same && c.tok[(size_t) i * K + ref[i]] == out[i];
                    if (!same) {
                        // greedy has no global score to compare: only the Viterbi arm accepts a near-tie
                        const double got = path_score(c, gp);
                        if (viterbi && got >= best - 1e-3 * std::fabs(best) - 1e-3) ++tie;
                        else ok = false;
                    }
                }
                if (!ok) {
                    ++bad;
                    std::printf("  MISMATCH q4=%d rows=%d seed=%d\n", q4, rows, seed);
                }
                cudaFree(d_hp); cudaFree(d_un); cudaFree(d_tok); cudaFree(d_pred); cudaFree(d_succ);
                cudaFree(d_anchor); cudaFree(d_out); cudaFree(d_prob);
            }
    std::printf("dflash2_select_test (%s): %d cases, %d mismatches, %d near-ties accepted%s",
                viterbi ? "STRATA_DF2_VITERBI=1, trellis" : "greedy", n, bad, tie, "");
    if (viterbi) std::printf(", the best path differs from the greedy walk in %d cases", differs_from_greedy);
    std::printf("\n");
    return bad == 0 ? 0 : 1;
}
