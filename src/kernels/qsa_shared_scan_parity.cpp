// src/kernels/qsa_shared_scan_parity.cpp - LEADS.md Part V row 6 (L3 + O8): the verify-window attention that scans the union of its
// rows' selections once (attn_chunk_shared_kernel, STRATA_VERIFY_SHARED_SCAN=1, chunk kernel 6 of qsa_decode_attn_chunks_only) against
// the default chunk kernel (kernel 0, one block per row), BITWISE: the partials (whole scratch, NaN-filled first, so a slot one kernel
// writes and the other does not shows) and the merged output, and the production entry qsa_decode_attn_batch (what the switch routes).
// Four KV formats (fp16, int8, q4_0, k8v4), page tables with unresident pages (scattered and a 64-page hole), n_q 1..16, caps up to
// 8192, widths from 0 to above 4096, row lists shaped like a verify window's: the identity prefix (short context), the indexer's
// top-k blocks with a few blocks swapped per row and a causal tail, independent lists, identical lists, the drafter's shifted
// consecutive windows, and unordered lists with repeats (the kernel's no-sharing fallback).  `--bench` times kernels 0 / 3 / 6 on the
// real shapes (kernel alone; the gate before an engine A/B is MOD_PLAN.md section 5).  Exit 77: no GPU.  GPU, synthetic, no model.
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_shared_scan_parity: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc((void**) &p, n * sizeof(T) + 256), "cudaMalloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "cudaMemset");
    return p;
}
template <typename T> T* upload(const std::vector<T>& h) {
    T* d = dalloc<T>(h.size());
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}

// fp16 bits drawn directly: a random sign, exponent 11..15 (|x| in [2^-4, 2)), a random mantissa; finite by construction.
// Scales are positive: INT8 [1/64, 1/32) (codes up to 127 give |x| < 4), Q4_0 [1/4, 1/2).
uint16_t f16_value(uint32_t r) { return (uint16_t) ((r & 0x8000u) | ((11u + (r >> 16) % 5u) << 10) | (r & 0x3FFu)); }
uint16_t f16_scale_q8(uint32_t r) { return (uint16_t) ((9u << 10) | (r & 0x3FFu)); }
uint16_t f16_scale_q4(uint32_t r) { return (uint16_t) ((13u << 10) | (r & 0x3FFu)); }

constexpr int kFmtF16 = 0, kFmtInt8 = 1, kFmtQ4 = 2, kFmtK8V4 = 3;
const char* fmt_name(int f) { return f == kFmtF16 ? "fp16" : f == kFmtInt8 ? "int8" : f == kFmtQ4 ? "q4_0" : "k8v4"; }

struct DevicePools {   // every format's pools over the same physical rows; `view` picks what a KV mode reads
    uint16_t *k16 = nullptr, *v16 = nullptr, *k8s = nullptr, *v8s = nullptr;
    int8_t *k8 = nullptr, *v8 = nullptr;
    uint8_t *k4 = nullptr, *v4 = nullptr;
    k::QsaAttnPools view(int fmt, const int32_t* table) const {
        k::QsaAttnPools p;
        p.page_table = table;
        if (fmt == kFmtF16) { p.k_pool = k16; p.v_pool = v16; }
        else if (fmt == kFmtInt8) { p.k_q = k8; p.v_q = v8; p.k_scale = k8s; p.v_scale = v8s; }
        else if (fmt == kFmtQ4) { p.k_q4 = k4; p.v_q4 = v4; }
        else { p.k_q = k8; p.k_scale = k8s; p.v_q4 = v4; }   // K8V4: INT8 K, Q4_0 V (qsa_decode_attn.cu kv_mode 3)
        return p;
    }
};

DevicePools make_pools(int64_t rows, int64_t D, std::mt19937& rng) {
    DevicePools p;
    {
        std::vector<uint16_t> h((size_t) (rows * D));
        for (auto& x : h) x = f16_value(rng());
        p.k16 = upload(h);
        for (auto& x : h) x = f16_value(rng());
        p.v16 = upload(h);
    }
    {
        std::vector<int8_t> c((size_t) (rows * D));
        for (auto& x : c) x = (int8_t) ((int) (rng() % 255u) - 127);
        p.k8 = upload(c);
        for (auto& x : c) x = (int8_t) ((int) (rng() % 255u) - 127);
        p.v8 = upload(c);
        std::vector<uint16_t> sc((size_t) (rows * (D / k::KV_Q8_GROUP)));
        for (auto& x : sc) x = f16_scale_q8(rng());
        p.k8s = upload(sc);
        for (auto& x : sc) x = f16_scale_q8(rng());
        p.v8s = upload(sc);
    }
    {
        const size_t blocks = (size_t) (rows * (D / k::QK4_0));
        std::vector<uint8_t> b(blocks * sizeof(k::block_q4_0));
        for (int side = 0; side < 2; ++side) {
            for (size_t i = 0; i < blocks; ++i) {
                k::block_q4_0 blk;
                blk.d = f16_scale_q4(rng());
                for (auto& q : blk.qs) q = (uint8_t) (rng() & 0xFFu);
                std::memcpy(b.data() + i * sizeof(k::block_q4_0), &blk, sizeof(blk));
            }
            (side == 0 ? p.k4 : p.v4) = upload(b);
        }
    }
    return p;
}

// the cells this harness can address (a 64K context plus slack), and where the 64 unresident pages in a row sit (cells [kHole, kHole + 256))
constexpr int64_t kCells = 69632;
constexpr int64_t kHole = 8192;
constexpr int kMaxQ = 16;
constexpr int64_t kMaxCap = 8192;

// ---- row lists ----
// shapes: 0 identity prefixes of growing width (short context: row i = cells 0 .. w_i - 1), 1 the indexer's top-k blocks (4 cells a block) with
// a few blocks swapped per row and a causal tail, 2 independent sorted lists, 3 identical lists, 4 the drafter's windows (consecutive
// cells, start shifted by 0..3 a row), 5 unordered with repeats (fallback)
constexpr int kShapes = 6;
const char* shape_name(int s) {
    static const char* n[kShapes] = {"identity", "topk-blocks", "independent", "identical", "drafter", "unordered"};
    return n[s];
}
struct Sel {
    std::vector<int32_t> ids;     // [n_q][cap]
    std::vector<int32_t> widths;  // [n_q]
};
Sel make_sel(int shape, int n_q, int64_t cap, int64_t width, std::mt19937& rng) {
    Sel s;
    s.ids.assign((size_t) (n_q * cap), 0);
    s.widths.assign((size_t) n_q, 0);
    // garbage past a row's width must be ignored
    for (auto& x : s.ids) x = (int32_t) (rng() % (uint32_t) kCells);
    std::vector<int32_t> base;
    {   // the shared top-k blocks of shape 1 and the shared list of shape 3
        std::set<int> blocks;
        const int64_t nb = std::max<int64_t>(1, width / 4);
        while ((int64_t) blocks.size() < nb) blocks.insert((int) (rng() % (uint32_t) (kCells / 4)));
        for (int b : blocks) for (int j = 0; j < 4; ++j) base.push_back(b * 4 + j);
    }
    const int64_t pos0 = 4 * (int64_t) (rng() % (uint32_t) (kCells / 4 - 8)) + 2;
    for (int i = 0; i < n_q; ++i) {
        std::vector<int32_t> v;
        int64_t w = width;
        if (shape == 0) {
            w = std::min<int64_t>(cap, width + i);
            for (int64_t j = 0; j < w; ++j) v.push_back((int32_t) j);
        } else if (shape == 1) {
            std::set<int32_t> cells(base.begin(), base.end());
            const int swaps = (int) (rng() % 40u);
            for (int sw = 0; sw < swaps && !cells.empty(); ++sw) {   // drop a random block, add another
                auto it = cells.begin();
                std::advance(it, (long) (rng() % cells.size() / 4 * 4));
                const int32_t b0 = *it / 4 * 4;
                for (int j = 0; j < 4; ++j) cells.erase(b0 + j);
                const int nb = (int) (rng() % (uint32_t) (kCells / 4));
                for (int j = 0; j < 4; ++j) cells.insert(nb * 4 + j);
            }
            for (int j = 0; j < 3; ++j) cells.insert((int32_t) (pos0 + i - j));   // the causal tail
            v.assign(cells.begin(), cells.end());
            w = std::min<int64_t>(cap, (int64_t) v.size());
        } else if (shape == 2) {
            std::set<int32_t> cells;
            while ((int64_t) cells.size() < width) cells.insert((int32_t) (rng() % (uint32_t) kCells));
            v.assign(cells.begin(), cells.end());
        } else if (shape == 3) {
            v = base;
            w = std::min<int64_t>(cap, (int64_t) v.size());
        } else if (shape == 4) {
            const int64_t start = std::max<int64_t>(0, (kHole - 64 * (int64_t) (rng() % 4)) + (int64_t) i * (int64_t) (rng() % 4));
            for (int64_t j = 0; j < w; ++j) v.push_back((int32_t) ((start + j) % kCells));
        } else {
            for (int64_t j = 0; j < w; ++j) v.push_back((int32_t) (rng() % (uint32_t) kCells));   // not ascending, repeats
        }
        w = std::min<int64_t>(w, cap);
        if ((int64_t) v.size() < w) w = (int64_t) v.size();
        for (int64_t j = 0; j < w; ++j) s.ids[(size_t) (i * cap + j)] = v[(size_t) j];
        s.widths[(size_t) i] = (int32_t) w;
    }
    return s;
}

// share of K / V loads the union saves in chunk terms: 1 - (distinct cells over every (chunk, row group)) / (cells summed over rows), host-side
double saved_share(const Sel& s, int n_q, int64_t cap) {
    double all = 0, uni = 0;
    for (int g0 = 0; g0 < n_q; g0 += 4) {
        const int nc = (int) ((cap + 63) / 64);
        for (int c = 0; c < nc; ++c) {
            std::set<int32_t> u;
            for (int r = g0; r < std::min(n_q, g0 + 4); ++r)
                for (int j = c * 64; j < std::min<int>((c + 1) * 64, s.widths[(size_t) r]); ++j) { u.insert(s.ids[(size_t) (r * cap + j)]); all += 1; }
            uni += (double) u.size();
        }
    }
    return all > 0 ? 1.0 - uni / all : 0.0;
}

struct Run {
    k::QsaShapes s = k::qsa_real_shapes();
    DevicePools pools;
    int32_t* table = nullptr;
    float *q = nullptr, *scratch[2] = {nullptr, nullptr}, *out[3] = {nullptr, nullptr, nullptr};
    int32_t *ids = nullptr, *steps = nullptr;
    void init(std::mt19937& rng) {
        const int64_t PS = s.page_size, pages = kCells / PS, H = s.n_head_kv, D = s.head_dim;
        std::vector<int32_t> tab((size_t) pages);
        for (int64_t i = 0; i < pages; ++i) tab[(size_t) i] = (int32_t) i;
        std::shuffle(tab.begin(), tab.end(), rng);
        for (int64_t i = 0; i < pages; ++i)
            if (rng() % 32u == 0) tab[(size_t) i] = -1;
        for (int64_t i = kHole / PS; i < (kHole + 256) / PS; ++i) tab[(size_t) i] = -1;
        table = upload(tab);
        pools = make_pools(pages * H * PS, D, rng);
        q = dalloc<float>((size_t) (kMaxQ * s.n_head * D));
        ids = dalloc<int32_t>((size_t) (kMaxQ * kMaxCap));
        steps = dalloc<int32_t>((size_t) (kMaxQ * k::kStepCount));
        for (auto& o : scratch) o = dalloc<float>((size_t) (k::qsa_decode_attn_scratch_floats(kMaxCap, s) * (uint64_t) kMaxQ));
        for (auto& o : out) o = dalloc<float>((size_t) (kMaxQ * s.n_head * D));
    }
    void upload_case(const Sel& sel, int n_q, int64_t cap, std::mt19937& rng) {
        const int64_t D = s.head_dim, NH = s.n_head;
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> hq((size_t) (n_q * NH * D));
        for (auto& x : hq) x = nd(rng);
        ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "q");
        std::vector<int32_t> hst((size_t) (n_q * k::kStepCount), 0);
        for (int i = 0; i < n_q; ++i) hst[(size_t) i * k::kStepCount + k::kStepWidth] = sel.widths[(size_t) i];
        ck(cudaMemcpy(ids, sel.ids.data(), sel.ids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");
        (void) cap;
    }
    // one case: kernel 0 (default) and kernel 6 (shared scan), partials and merged output, bitwise; and the production entry
    bool one(int fmt, int shape, int64_t cap, int n_q, int64_t width, std::mt19937& rng, double* saved) {
        const int64_t D = s.head_dim, NH = s.n_head;
        const Sel sel = make_sel(shape, n_q, cap, width, rng);
        upload_case(sel, n_q, cap, rng);
        *saved = saved_share(sel, n_q, cap);
        const size_t n = (size_t) (n_q * NH * D);
        const size_t sc = (size_t) k::qsa_decode_attn_scratch_floats(cap, s) * (size_t) n_q;
        std::vector<float> part[2], res[3];
        const int kern[2] = {0, 6};
        for (int w = 0; w < 2; ++w) {
            ck(cudaMemset(scratch[w], 0xFF, sc * 4), "scratch NaN");
            ck(cudaMemset(out[w], 0xFF, n * 4), "out NaN");
            k::qsa_decode_attn_chunks_only(q, pools.view(fmt, table), ids, steps, cap, s, scratch[w], n_q, kern[w], nullptr);
            k::qsa_decode_attn_merge_only(steps, cap, s, scratch[w], out[w], n_q, 0, nullptr);
            ck(cudaDeviceSynchronize(), "attention");
            part[w].resize(sc);
            res[w].resize(n);
            ck(cudaMemcpy(part[w].data(), scratch[w], sc * 4, cudaMemcpyDeviceToHost), "d2h");
            ck(cudaMemcpy(res[w].data(), out[w], n * 4, cudaMemcpyDeviceToHost), "d2h");
        }
        // the production entry (the environment's choice: with STRATA_VERIFY_SHARED_SCAN=1 the shared scan, else the default kernels)
        ck(cudaMemset(scratch[0], 0xFF, sc * 4), "scratch NaN");
        ck(cudaMemset(out[2], 0xFF, n * 4), "out NaN");
        k::qsa_decode_attn_batch(q, pools.view(fmt, table), ids, steps, cap, s, scratch[0], out[2], n_q, nullptr);
        ck(cudaDeviceSynchronize(), "batch");
        res[2].resize(n);
        ck(cudaMemcpy(res[2].data(), out[2], n * 4, cudaMemcpyDeviceToHost), "d2h");
        const bool p_same = std::memcmp(part[0].data(), part[1].data(), sc * 4) == 0;
        const bool o_same = std::memcmp(res[0].data(), res[1].data(), n * 4) == 0;
        const bool b_same = std::memcmp(res[0].data(), res[2].data(), n * 4) == 0;
        if (!(p_same && o_same && b_same)) {
            std::printf("FAIL %s %s cap %lld n_q %d width %lld: partials %s, merged %s, production entry %s\n", fmt_name(fmt), shape_name(shape),
                        (long long) cap, n_q, (long long) width, p_same ? "same" : "DIFFER", o_same ? "same" : "DIFFER", b_same ? "same" : "DIFFER");
            if (!p_same) {
                size_t first = 0;
                while (first < sc && std::memcmp(&part[0][first], &part[1][first], 4) == 0) ++first;
                std::printf("  first differing scratch float %zu\n", first);
            }
        }
        return p_same && o_same && b_same;
    }
    // ---- --bench: kernel time, chunk pass + merge, median of `reps` launches ----
    double time_us(int fmt, int kernel, int n_q, int64_t cap, int reps) {
        cudaEvent_t a, b;
        ck(cudaEventCreate(&a), "event");
        ck(cudaEventCreate(&b), "event");
        std::vector<float> ts;
        for (int r = 0; r < reps + 3; ++r) {
            ck(cudaEventRecord(a, nullptr), "rec");
            for (int rep = 0; rep < 10; ++rep) {
                k::qsa_decode_attn_chunks_only(q, pools.view(fmt, table), ids, steps, cap, s, scratch[0], n_q, kernel, nullptr);
                k::qsa_decode_attn_merge_only(steps, cap, s, scratch[0], out[0], n_q, 0, nullptr);
            }
            ck(cudaEventRecord(b, nullptr), "rec");
            ck(cudaEventSynchronize(b), "sync");
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, a, b), "elapsed");
            if (r >= 3) ts.push_back(ms * 100.0f);   // us per launch pair
        }
        std::sort(ts.begin(), ts.end());
        ck(cudaEventDestroy(a), "event");
        ck(cudaEventDestroy(b), "event");
        return ts[ts.size() / 2];
    }
};

int bench(Run& run, std::mt19937& rng) {
    std::printf("kernel alone (chunk pass + merge), us per call, median of 20 x 10 launches; ratio = time of T rows over time of 1 row of the same kernel\n");
    std::printf("fmt   shape        width  T  | default  vwin2  shared | ratio(def) ratio(shared) | shared vs default\n");
    for (int fmt : {kFmtInt8, kFmtF16, kFmtQ4, kFmtK8V4})
        for (int shape : {0, 1, 2})
            for (int64_t width : {2051LL, 4099LL}) {
                const int64_t cap = (width + 63) / 64 * 64;
                double one0 = 0, one6 = 0;
                for (int n_q : {1, 2, 3, 4, 8, 12, 16}) {
                    const Sel sel = make_sel(shape, n_q, cap, width, rng);
                    run.upload_case(sel, n_q, cap, rng);
                    const double d = run.time_us(fmt, 0, n_q, cap, 20);
                    const double v = run.time_us(fmt, 3, n_q, cap, 20);
                    const double sh = run.time_us(fmt, 6, n_q, cap, 20);
                    if (n_q == 1) { one0 = d; one6 = sh; }
                    std::printf("%-5s %-12s %5lld %2d  | %7.1f %7.1f %7.1f | %6.2fx %6.2fx | %+6.1f%%\n", fmt_name(fmt), shape_name(shape), (long long) width, n_q, d, v, sh,
                                d / one0, sh / one6, (d / sh - 1.0) * 100.0);
                }
            }
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) { std::puts("SKIP: no GPU"); return 77; }
    std::mt19937 rng(95);
    Run run;
    run.init(rng);
    if (argc > 1 && std::string(argv[1]) == "--bench") return bench(run, rng);
    const bool env_on = std::getenv("STRATA_VERIFY_SHARED_SCAN") != nullptr;
    const int64_t wl[] = {0, 1, 63, 64, 65, 127, 1023, 2051, 2048, 3000, 4099, 8190};
    int cases = 0, bad = 0;
    double saved_sum = 0;
    double saved_by_shape[kShapes] = {};
    int n_by_shape[kShapes] = {};
    for (int fmt = 0; fmt < 4; ++fmt)
        for (int shape = 0; shape < kShapes; ++shape)
            for (int64_t cap : {1000LL, 2112LL, 4160LL, 8192LL})
                for (int n_q : {1, 2, 3, 4, 5, 8, 12, 16})
                    for (int rep = 0; rep < (shape == 1 ? 3 : 2); ++rep) {
                        int64_t width = wl[rng() % (sizeof(wl) / sizeof(wl[0]))];
                        if (rep == 0 && cap != 1000) width = std::min<int64_t>(cap, shape == 1 || shape == 3 ? 2051 : width);   // a real-width case in every cell
                        width = std::min<int64_t>(width, cap);
                        double sv = 0;
                        ++cases;
                        if (!run.one(fmt, shape, cap, n_q, width, rng, &sv)) ++bad;
                        saved_sum += sv;
                        saved_by_shape[shape] += sv;
                        ++n_by_shape[shape];
                    }
    std::printf("K/V loads a shared scan saves (host count over the cases, mean): all %.1f%%", 100.0 * saved_sum / cases);
    for (int s = 0; s < kShapes; ++s) std::printf(", %s %.1f%%", shape_name(s), 100.0 * saved_by_shape[s] / std::max(1, n_by_shape[s]));
    std::printf("\n%s: %d of %d shared-scan attention cases bitwise equal to the default (partials, merged output, production entry; STRATA_VERIFY_SHARED_SCAN %s)\n",
                bad ? "FAIL" : "PASS", cases - bad, cases, env_on ? "set" : "unset");
    return bad ? 1 : 0;
}
