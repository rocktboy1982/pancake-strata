// xtx_fuse_parity: every fused launch of STRATA_XTX_FUSE (core/xtx_fuse.hpp) against the separate launches it replaces, on synthetic
// weights.  "bits" cases must match bit for bit; "close" cases (another order of the same additions) within 3e-6 of the largest value.
// Run it on a gfx11 card with STRATA_HIP_FAST_DEC=1 (or STRATA_RDNA23=1); without it the kernels decline and the test fails.  No model.
// The routed experts' kernels have their own check in xtx_expert_bench, the segmented Q8_0 launch and the router in rdna_seg_bench.
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::kernels;

namespace {
cudaStream_t s;
std::mt19937 rng(2045);
int cases = 0, bad = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <class T> T* dev(size_t n) { T* p; ck(cudaMalloc((void**) &p, n * sizeof(T)), "alloc"); ck(cudaMemset(p, 0, n * sizeof(T)), "zero"); return p; }
template <class T> T* up(const std::vector<T>& v) { T* p = dev<T>(v.size()); ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "up"); return p; }
template <class T> std::vector<T> get(const T* d, size_t n) {
    ck(cudaStreamSynchronize(s), "sync");
    std::vector<T> v(n);
    ck(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "get");
    return v;
}
void took(bool ok, const char* what) {
    if (!ok) { std::printf("%s: declined (STRATA_HIP_FAST_DEC=1 or STRATA_RDNA23=1 on a gfx11 card?)\n", what); std::exit(3); }
}
template <class T> void bits(const char* what, int n_tok, const std::vector<T>& a, const std::vector<T>& b) {
    ++cases;
    if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) != 0) {
        size_t d = 0;
        for (size_t i = 0; i < a.size(); ++i) d += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
        ++bad;
        std::printf("FAIL %s T=%d: %zu of %zu values differ\n", what, n_tok, d, a.size());
    }
}
void close_to(const char* what, int n_tok, const std::vector<float>& a, const std::vector<float>& b) {
    ++cases;
    double md = 0, mag = 0;
    bool finite = true;
    for (size_t i = 0; i < a.size(); ++i) {
        finite = finite && std::isfinite(a[i]) && std::isfinite(b[i]);
        md = std::max(md, (double) std::fabs(a[i] - b[i]));
        mag = std::max(mag, (double) std::fabs(b[i]));
    }
    if (!finite || !(mag > 0) || !(md <= 3e-6 * mag)) { ++bad; std::printf("FAIL %s T=%d: max difference %.3g of %.3g\n", what, n_tok, md, mag); }
}

std::vector<float> normal(size_t n, float k = 1.0f) {
    std::normal_distribution<float> nd;
    std::vector<float> v(n);
    for (auto& x : v) x = k * nd(rng);
    return v;
}
std::vector<uint16_t> bf16(size_t n) {
    const auto f = normal(n, 0.05f);
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) { uint32_t u; std::memcpy(&u, &f[i], 4); v[i] = (uint16_t) (u >> 16); }
    return v;
}
// random blocks of a GGUF type whose FP16 scale leads the block: 2 (18 bytes), 8 (34), 12 (144), 13 (176), 23 (136)
std::vector<uint8_t> blocks(int type, int n_in, int n_out) {
    std::vector<uint8_t> h(native_mmvq_weight_bytes(type, n_in, n_out));
    for (auto& b : h) b = (uint8_t) rng();
    const size_t B = type == 2 ? 18 : type == 8 ? 34 : type == 12 ? 144 : type == 13 ? 176 : 136;
    auto half = [&](size_t at, uint16_t v) { h[at] = v & 255; h[at + 1] = v >> 8; };
    for (size_t o = 0; o + B <= h.size(); o += B) {
        half(o, (uint16_t) ((type == 2 || type == 8 ? 0x1E00 : 0x0600) + (rng() & 0xff)));
        if (type == 12 || type == 13) half(o + 2, (uint16_t) (0x0980 + (rng() & 0xff)));
    }
    return h;
}
constexpr int N = 2048;
constexpr float EPS = 1e-6f;

// STRATA_XTX_FUSE & 8: the GDN's qkv and z of one K-quant type in one launch
void kq_pair() {
    float *x = up(normal(8 * N)), *a0 = dev<float>(8 * 8192), *a1 = dev<float>(8 * 4096), *b0 = dev<float>(8 * 8192), *b1 = dev<float>(8 * 4096);
    uint8_t* xq = dev<uint8_t>(native_q8_1_bytes(N, 8));
    for (int type : {12, 13, 23}) {
        const uint8_t *w0 = up(blocks(type, N, 8192)), *w1 = up(blocks(type, N, 4096));
        for (int T = 1; T <= 8; ++T) {
            native_quantize_q8_1(x, xq, N, T, s);
            native_mmvq(type, w0, xq, a0, N, 8192, T, s);
            native_mmvq(type, w1, xq, a1, N, 4096, T, s);
            took(native_kq_pair_mmvq(type, w0, b0, 8192, w1, b1, 4096, xq, N, T, s), "native_kq_pair_mmvq");
            char name[64];
            std::snprintf(name, sizeof name, "K-quant pair type %d", type);
            bits(name, T, get(b0, (size_t) T * 8192), get(a0, (size_t) T * 8192));
            bits(name, T, get(b1, (size_t) T * 4096), get(a1, (size_t) T * 4096));
        }
    }
}

// STRATA_XTX_FUSE & 64 / 1024 / 2048: Q8_0 segments, packed in place or not, alone and with BF16 rows
void segments() {
    const int out[3] = {8192, 512, 512};
    const auto h0 = blocks(8, N, out[0]);
    std::vector<uint8_t> packed(h0.size());
    native_q8_0_pack_host(h0.data(), packed.data(), N, out[0]);
    const uint8_t *g0 = up(h0), *p0 = up(packed), *w1 = up(blocks(8, N, out[1])), *w2 = up(blocks(8, N, out[2]));
    native_q8_0_packed_register(p0, p0, N, out[0]);
    const uint16_t *bk = up(bf16((size_t) N * 128)), *bq = up(bf16((size_t) N * 512)), *al = up(bf16((size_t) N * 32)), *be = up(bf16((size_t) N * 32));
    float *x = up(normal(8 * N)), *dt = up(normal(32)), *sa = up(normal(32));
    uint8_t* xq = dev<uint8_t>(native_q8_1_bytes(N, 8));
    float *ya[3], *yb[3], *ba = dev<float>(8 * 512), *bb = dev<float>(8 * 512), *ka = dev<float>(8 * 512), *kb = dev<float>(8 * 512);
    for (int i = 0; i < 3; ++i) { ya[i] = dev<float>((size_t) 8 * out[i]); yb[i] = dev<float>((size_t) 8 * out[i]); }
    const void *wg[3] = {g0, w1, w2}, *wp[3] = {p0, w1, w2};
    const uint16_t *qsa[2] = {bk, bq}, *gdn[2] = {al, be};
    float* by[2] = {kb, bb};
    const int qsa_n[2] = {128, 512}, gdn_n[2] = {32, 32};
    for (int T = 1; T <= 8; ++T) {
        native_quantize_q8_1(x, xq, N, T, s);
        took(rdna_q80_seg_mmvq(wg, ya, out, 3, xq, N, T, s), "rdna_q80_seg_mmvq");
        std::vector<float> ref[3];
        for (int i = 0; i < 3; ++i) ref[i] = get(ya[i], (size_t) T * out[i]);
        auto same = [&](const char* what) { for (int i = 0; i < 3; ++i) bits(what, T, get(yb[i], (size_t) T * out[i]), ref[i]); };
        took(rdna_q80_seg_mmvq(wp, yb, out, 3, xq, N, T, s), "rdna_q80_seg_mmvq in place");
        same("segments packed in place");
        for (int planes = 0; planes < 2; ++planes) {
            took(rdna_seg_mix(qsa, by, qsa_n, 2, planes ? wp : wg, yb, out, 3, x, xq, N, T, nullptr, nullptr, s), "rdna_seg_mix");
            same("segments beside BF16 rows");
        }
        bf16_gemv_fp32_mmvf_multi(x, N, bk, ka, 128, N, 128, T, s);
        bf16_gemv_fp32_mmvf_multi(x, N, bq, ba, 512, N, 512, T, s);
        close_to("indexer key beside q, k, v", T, get(kb, (size_t) T * 128), get(ka, (size_t) T * 128));
        close_to("indexer query beside q, k, v", T, get(bb, (size_t) T * 512), get(ba, (size_t) T * 512));
        took(rdna_seg_mix(gdn, by, gdn_n, 2, wg, yb, out, 2, x, xq, N, T, dt, sa, s), "rdna_seg_mix GDN");
        gdn_ab_multi(x, al, be, dt, sa, ka, ba, N, 32, T, s);
        close_to("GDN gate beside qkv, z", T, get(kb, (size_t) T * 32), get(ka, (size_t) T * 32));
        close_to("GDN beta beside qkv, z", T, get(bb, (size_t) T * 32), get(ba, (size_t) T * 32));
    }
    native_q8_0_packed_unregister(p0);
}

// STRATA_XTX_FUSE & 262144: the attention output's gate and its q8_1 image
void gate_quantize() {
    const int NH = 16, HD = 256;
    float *a = up(normal(8 * NH * HD)), *q = up(normal(8 * NH * 2 * HD)), *g = dev<float>(8 * NH * HD);
    uint8_t *xa = dev<uint8_t>(native_q8_1_bytes(NH * HD, 8)), *xb = dev<uint8_t>(native_q8_1_bytes(NH * HD, 8));
    for (int T = 1; T <= 8; ++T) {
        native_qsa_gate_apply(a, q, g, T * NH, HD, s);
        native_quantize_q8_1(g, xa, NH * HD, T, s);
        native_qsa_gate_quantize(a, q, xb, T * NH, HD, s);
        const size_t n = native_q8_1_bytes(NH * HD, T);
        bits("gate + quantize", T, get(xb, n), get(xa, n));
    }
}

// STRATA_XTX_FUSE & 131072 / 134217728: q, k and the indexer's query normed and rotated, the tail snapshot copied
void norm_rope() {
    const int NH = 16, NKV = 2, HD = 256, IQ = 4, ID = 128, TS = 3 * 128;
    const auto hq = normal(8 * NH * 2 * HD);
    float *q = up(hq), *k = up(normal(8 * NKV * HD)), *qi = up(normal(8 * IQ * ID));
    float *gq = up(normal(HD)), *gk = up(normal(HD)), *gi = up(normal(ID)), *tail = up(normal(TS));
    std::vector<float> rows((size_t) 8 * NH * HD);
    for (int r = 0; r < 8 * NH; ++r) std::copy_n(&hq[(size_t) r * 2 * HD], HD, &rows[(size_t) r * HD]);
    float *q1 = up(rows), *aq = dev<float>(8 * NH * HD), *ak = dev<float>(8 * NKV * HD), *ai = dev<float>(8 * IQ * ID);
    float *bq = dev<float>(8 * NH * HD), *bk = dev<float>(8 * NKV * HD), *bi = dev<float>(8 * IQ * ID), *snap = dev<float>(TS);
    std::vector<int32_t> pos(8 * NH);
    for (int i = 0; i < 8 * NH; ++i) pos[i] = 70001 + i / 3;
    const int32_t* p = up(pos);
    const RopeScaling rs{};
    for (int T = 1; T <= 8; ++T) {
        auto pair = [&](const float* x, const float* g, float* y, int n_rows, int cols) {
            native_qsa_rms_norm_weighted(x, g, y, cols, n_rows, EPS, s);
            native_rope_apply(y, y, n_rows, cols, 64, rs, p, s);
        };
        pair(q1, gq, aq, T * NH, HD);
        pair(k, gk, ak, T * NKV, HD);
        pair(qi, gi, ai, T * IQ, ID);
        native_qsa_norm_rope_segs({q, 2 * HD, gq, bq, T * NH, HD, p}, {k, HD, gk, bk, T * NKV, HD, p}, {qi, ID, gi, bi, T * IQ, ID, p}, 64, EPS, rs, s,
                                  tail, snap, TS);
        bits("norm + rope q", T, get(bq, (size_t) T * NH * HD), get(aq, (size_t) T * NH * HD));
        bits("norm + rope k", T, get(bk, (size_t) T * NKV * HD), get(ak, (size_t) T * NKV * HD));
        bits("norm + rope indexer query", T, get(bi, (size_t) T * IQ * ID), get(ai, (size_t) T * IQ * ID));
        bits("indexer tail snapshot", T, get(snap, TS), get(tail, TS));
    }
}

// STRATA_XTX_FUSE & 33554432: the draft layer's two inputs and its Q4_0 head
void draft_step() {
    const int HC = 4, NV = 32000;
    float *emb = up(normal(8 * N)), *hid = up(normal(8 * HC * N)), *ge = up(normal(N)), *gh = up(normal(HC * N));
    float *en = dev<float>(8 * N), *hn = dev<float>(8 * HC * N), *e2 = dev<float>(8 * N), *h2 = dev<float>(8 * HC * N), *r = dev<float>(8 * HC * N);
    const size_t row = native_q8_1_bytes(N, 1);
    uint8_t *qe = dev<uint8_t>(8 * row), *qh = dev<uint8_t>(8 * HC * row), *re = dev<uint8_t>(8 * row), *rh = dev<uint8_t>(8 * HC * row);
    const uint8_t *we = up(blocks(8, N, N)), *wh = up(blocks(8, N, N)), *head = up(blocks(2, N, NV));
    for (int T = 1; T <= 8; ++T) {
        native_qsa_rms_norm_weighted(emb, ge, en, N, T, EPS, s);
        native_quantize_q8_1(en, re, N, T, s);
        native_qsa_rms_norm_weighted(hid, gh, hn, HC * N, T, EPS, s);
        for (int t = 0; t < T; ++t) native_quantize_q8_1(hn + (size_t) t * HC * N, rh + (size_t) t * HC * row, N, HC, s);
        native_mtp_norm_quantize(emb, ge, qe, hid, gh, qh, N, HC, T, EPS, s);
        // the norm's sum runs in another order: compare the numbers the images stand for, one quantization step apart at most
        auto image = [&](const char* what, const uint8_t* a, const uint8_t* b, size_t n) {
            const auto va = get(a, n), vb = get(b, n);
            ++cases;
            size_t d = 0;
            for (size_t o = 0; o < n; o += 36) {
                uint16_t da, db;
                std::memcpy(&da, &va[o], 2);
                std::memcpy(&db, &vb[o], 2);
                bool ok = std::abs((int) da - (int) db) <= 1;
                for (int i = 4; i < 36; ++i) ok = ok && std::abs((int) (int8_t) va[o + i] - (int) (int8_t) vb[o + i]) <= 1;
                d += !ok;
            }
            if (d) { ++bad; std::printf("FAIL %s T=%d: %zu blocks differ by more than one step\n", what, T, d); }
        };
        image("draft embedding norm + quantize", qe, re, T * row);
        image("draft hidden norm + quantize", qh, rh, T * HC * row);
        native_mmvq(8, we, re, e2, N, N, T, s);
        for (int t = 0; t < T; ++t) native_mmvq(8, wh, rh + (size_t) t * HC * row, h2 + (size_t) t * HC * N, N, N, HC, s);
        took(rdna_mtp_fc(we, wh, re, rh, r, N, HC, T, s), "rdna_mtp_fc");
        const auto he = get(e2, (size_t) T * N);
        auto want = get(h2, (size_t) T * HC * N);
        for (size_t i = 0; i < want.size(); ++i) want[i] += he[i / (HC * N) * N + i % N];
        close_to("draft projections + sum", T, get(r, want.size()), want);
    }
    float *la = dev<float>(NV), *lb = dev<float>(NV);
    native_mmvq(2, head, re, la, N, NV, 1, s);
    took(rdna_q40_head(head, re, lb, N, NV, s), "rdna_q40_head");
    close_to("draft Q4_0 head", 1, get(lb, NV), get(la, NV));
}

#ifdef STRATA_Q4_OPT
// STRATA_XTX_FUSE & 128 / 4096 / 2097152: the plan with the router's top-8, with the whole router launch, and with the doorbell
void plans() {
    const int NE = 256, K = 8, FF = 512;
    const long long capx = (long long) kVerifyMaxT * K, blob = 4096 * 31;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    const size_t words = (size_t) (ptr_off + 4 * capx + capx + 16);
    uint8_t* const base = reinterpret_cast<uint8_t*>(uintptr_t(0x40000000));   // never dereferenced
    std::vector<int32_t> all(NE), some(NE);
    for (int e = 0; e < NE; ++e) { all[e] = (e * 37 + 11) % 1000; some[e] = e % 5 == 0 ? -1 : all[e]; }
    const int32_t *d_all = up(all), *d_some = up(some);
    const uint16_t *wr = up(bf16((size_t) NE * N)), *wg = up(bf16(N));
    const uint8_t *gu = up(blocks(8, N, FF)), *uu = up(blocks(8, N, FF));
    uint8_t* xq = dev<uint8_t>(native_q8_1_bytes(N, 8));
    float *lg[2], *wt[2], *sg[2], *ga[2], *ua[2], *xo[2];
    int32_t *ids[2], *pl[2], *io[2];
    uint32_t *err[2], *seq[2];
    for (int i = 0; i < 2; ++i) {
        lg[i] = dev<float>(8 * NE); wt[i] = dev<float>(8 * K); sg[i] = dev<float>(8); ga[i] = dev<float>(8 * FF); ua[i] = dev<float>(8 * FF);
        xo[i] = dev<float>(8 * N); ids[i] = dev<int32_t>(8 * K); pl[i] = dev<int32_t>(words); io[i] = dev<int32_t>(8 * K);
        err[i] = dev<uint32_t>(1); seq[i] = dev<uint32_t>(1);
    }
    auto plan = [&](const int32_t* p) {   // the words the experts' launch reads
        const auto v = get(p, words);
        const int g = std::clamp(v[0], 0, (int) capx), n = std::clamp(v[1], 0, (int) capx);
        std::vector<int32_t> out(v.begin(), v.begin() + 3);
        auto add = [&](size_t at, size_t c) { out.insert(out.end(), v.begin() + at, v.begin() + at + c); };
        add(4, g + 1); add(4 + capx + 1, n); add(4 + 2 * capx + 1, n); add(ptr_off, 2 * (size_t) g);
        return out;
    };
    for (int round = 0; round < 20; ++round) {
        float* x = up(normal(8 * N));
        for (int T = 1; T <= 8; ++T) {
            native_quantize_q8_1(x, xq, N, T, s);
            took(rdna_route_shared(x, N, wr, lg[0], NE, wg, sg[0], xq, gu, uu, ga[0], ua[0], FF, T, s), "rdna_route_shared");
            native_router_topk_logits(lg[0], ids[0], wt[0], T, s);
            resident_plan(ids[0], T * K, K, d_all, NE, base, nullptr, blob, pl[0], capx, nullptr, 0, s, err[0]);
            const auto id = get(ids[0], T * K);
            const auto w = get(wt[0], T * K);
            const auto p = plan(pl[0]);
            auto routed = [&](const char* what) {
                bits(what, T, get(ids[1], T * K), id);
                bits(what, T, get(wt[1], T * K), w);
                bits(what, T, plan(pl[1]), p);
            };
            took(xtx_route_plan(lg[0], ids[1], wt[1], T, d_all, base, nullptr, blob, pl[1], capx, err[1], s), "xtx_route_plan");
            routed("top-8 + plan");
            took(xtx_route_shared_plan(x, N, wr, lg[1], wg, sg[1], xq, gu, uu, ga[1], ua[1], FF, T, ids[1], wt[1], d_all, base, nullptr, blob, pl[1], capx,
                                       err[1], s), "xtx_route_shared_plan");
            routed("router + shared gate / up + plan");
            bits("router logits", T, get(lg[1], T * NE), get(lg[0], T * NE));
            bits("shared expert's gate row", T, get(sg[1], T), get(sg[0], T));
            bits("shared expert's gate", T, get(ga[1], T * FF), get(ga[0], T * FF));
            bits("shared expert's up", T, get(ua[1], T * FF), get(ua[0], T * FF));
            bits("plan errors", T, get(err[1], 1), get(err[0], 1));
            for (const int32_t* res : {d_all, d_some}) {
                resident_hits_plan(ids[0], T * K, K, res, NE, base, nullptr, blob, pl[0], capx, s);
                doorbell_publish_res(x, ids[0], res, NE, T * N, T * K, xo[0], io[0], seq[0], s);
                took(plan_and_ring(ids[0], T * K, K, res, NE, base, nullptr, blob, pl[1], capx, x, T * N, xo[1], io[1], seq[1], s), "plan_and_ring");
                bits("hits plan + doorbell: plan", T, plan(pl[1]), plan(pl[0]));
                bits("hits plan + doorbell: ids", T, get(io[1], T * K), get(io[0], T * K));
                bits("hits plan + doorbell: rows", T, get(xo[1], T * N), get(xo[0], T * N));
                bits("hits plan + doorbell: ring", T, get(seq[1], 1), get(seq[0], 1));
            }
        }
        ck(cudaFree(x), "free");
    }
}
#endif
}  // namespace

int main() {
    ck(cudaStreamCreate(&s), "stream");
    kq_pair();
    segments();
    gate_quantize();
    norm_rope();
    draft_step();
#ifdef STRATA_Q4_OPT
    plans();
#endif
    std::printf("xtx_fuse_parity: %d comparisons, %d failed\n", cases, bad);
    return bad ? 1 : 0;
}
