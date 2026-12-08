// tools/pancake/bw_kit/iq_row_bw.cpp - bandwidth kit (b): the engine's REAL IQ2_XS gate/up row kernel (iq256_gu_rows, engine/src/kernels/cpu/iq_avx2*.cpp)
// over a multi-GiB buffer of experts, with the three row-scheduling policies side by side.  No model, no GPU.
//
// Built by the engine's CMake as target bw_iq_rows (STRATA_BUILD_TESTS=ON, x86): cmake --build build-hip --target bw_iq_rows
// Run on an IDLE box:
//   bw_iq_rows --gib 4 --threads 1,2,4,8,12,16 --mode dyn,static,static-ccd,ccd-expert --distinct 8 --calls 2000 --pool-experts 0
// A 'layer call' is what the decode window does on the pool: `distinct` random experts (gate rows at blob, up rows at blob + up_off, 640 rows each, H = 2560,
// IQ2_XS rows of 740 bytes, one token), every expert cold (--pool-experts 0 = drawn from the whole buffer) or from a small hot set (--pool-experts 8: the same
// experts again and again, the case where per-core ownership could keep rows in L2 / L3).  Every thread joins a spin barrier before and after each call, like the
// pool's publish and park.
// Modes (rows of expert e are 0..639; R = distinct * 640 rows per call):
//   dyn         the pool's default: 3 tasks per thread, a task = an equal range of the call's R rows, claimed with one atomic counter
//   static      thread j owns rows [640*j/n, 640*(j+1)/n) of EVERY expert (STRATA_POOL_STATIC), threads placed alternating CCD0 / CCD1
//   static-ccd  the same ranges, threads placed CCD-major (thread 0..7 on CCD0, 8..15 on CCD1): one CCD owns the first half of every expert, the other the second
//   ccd-expert  expert e belongs to CCD e % ccds; its 640 rows are split over that CCD's threads (a whole expert stays in one CCD's L3)
// Options: --place spread|ccdmajor|ccd0|none overrides the placement of dyn (default spread); --cores 16 --ccds 2 --smt-stride 16 --win-adjacent 0|1 as dram_bw.
// Columns: mode threads place pool_experts distinct calls bytes_per_call us_per_call_median us_per_call_mean us_per_row gbs_median gbs_mean hash status
// us_per_row is per gate/up row pair (one gate row and one up row, 1480 bytes).  hash = FNV of the outputs of the first 8 calls: identical in every mode of one seed.
#include "../../../tools/pancake/bw_kit/bw_common.hpp"

#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"

#include <cstring>

namespace cpu = strata::kernels::cpu;

namespace {

constexpr int kH = 2560, kFF = 640, kType = 17;   // IQ2_XS
constexpr size_t kBlk = 74, kRow = (size_t) (kH / 256) * kBlk;   // 740 bytes per gate/up row
constexpr size_t kUpOff = (size_t) kFF * kRow, kBlob = 2 * kUpOff;   // gate rows then up rows: 947,200 bytes

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 12345) {}
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
};

struct Shared {
    const uint8_t* blob[16] = {};
    int nb = 0;
    float* ff[16] = {};       // per expert, 640 floats
    const void* act = nullptr;
    int mode = 0;             // 0 dyn, 1 static, 2 static-ccd (same code as 1), 3 ccd-expert
    int threads = 1, ccds = 2;
    std::atomic<int> head{0};
    int tasks = 0;
    std::atomic<bool> quit{false};
};

void run_rows(Shared& S, int e, int r0, int r1) {
    if (r1 <= r0) return;
    const void* act[1] = {S.act};
    float* ff[1] = {S.ff[e]};
    cpu::iq256_gu_rows(kType, S.blob[e], kRow, kUpOff, kH, act, 1, ff, r0, r1);
}

void do_work(Shared& S, int id) {
    const int n = S.threads;
    if (S.mode == 1 || S.mode == 2) {
        const int r0 = (int) ((int64_t) kFF * id / n), r1 = (int) ((int64_t) kFF * (id + 1) / n);
        for (int e = 0; e < S.nb; ++e) run_rows(S, e, r0, r1);
    } else if (S.mode == 3) {
        const int ccds = n >= S.ccds ? S.ccds : 1, per = (std::max)(1, n / ccds);   // fewer threads than CCDs: one group
        const int my_ccd = (std::min)(id / per, ccds - 1), idx = id - my_ccd * per;
        const int in_ccd = my_ccd == ccds - 1 ? n - my_ccd * per : per;
        const int r0 = (int) ((int64_t) kFF * idx / in_ccd), r1 = (int) ((int64_t) kFF * (idx + 1) / in_ccd);
        for (int e = my_ccd; e < S.nb; e += ccds) run_rows(S, e, r0, r1);
    } else {
        const int64_t R = (int64_t) S.nb * kFF;
        for (;;) {
            const int j = S.head.fetch_add(1, std::memory_order_acq_rel);
            if (j >= S.tasks) break;
            const int64_t g0 = R * j / S.tasks, g1 = R * (j + 1) / S.tasks;
            for (int64_t g = g0; g < g1;) {
                const int e = (int) (g / kFF), l0 = (int) (g % kFF);
                const int l1 = (int) (std::min<int64_t>(kFF, l0 + (g1 - g)));
                run_rows(S, e, l0, l1);
                g += l1 - l0;
            }
        }
    }
}

uint64_t fnv(const float* p, size_t n, uint64_t h) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n * 4; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

}  // namespace

int main(int argc, char** argv) {
    double gib = 4;
    std::vector<long long> threads{1, 2, 4, 8, 12, 16}, pool_experts{0};
    std::vector<std::string> modes{"dyn", "static", "static-ccd", "ccd-expert"};
    std::string place = "spread";
    int distinct = 8, calls = 2000, seed = 1, huge = 1;
    bw::Topo topo;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i];
        const char* v = argv[i + 1];
        if (k == "--gib") gib = std::atof(v);
        else if (k == "--threads") threads = bw::split_ll(v);
        else if (k == "--mode") modes = bw::split(v);
        else if (k == "--place") place = v;
        else if (k == "--distinct") distinct = std::atoi(v);
        else if (k == "--calls") calls = std::atoi(v);
        else if (k == "--pool-experts") pool_experts = bw::split_ll(v);
        else if (k == "--seed") seed = std::atoi(v);
        else if (k == "--huge") huge = std::atoi(v);
        else if (k == "--cores") topo.cores = std::atoi(v);
        else if (k == "--ccds") topo.ccds = std::atoi(v);
        else if (k == "--smt-stride") topo.smt_stride = std::atoi(v);
        else if (k == "--win-adjacent") topo.win_adjacent = std::atoi(v) != 0;
        else { std::fprintf(stderr, "bw_iq_rows: unknown option %s\n", k.c_str()); return 2; }
    }
    if (!cpu::cpu_avx2_ok() || !cpu::iq256_supported(kType)) { std::fprintf(stderr, "bw_iq_rows: needs AVX2 and the IQ2_XS kernel\n"); return 3; }
    distinct = (std::max)(1, (std::min)(16, distinct));
    const size_t nblob = (size_t) (gib * 1024.0 * 1024.0 * 1024.0) / kBlob;
    bw::Mem mem = bw::mem_alloc(nblob * kBlob, huge != 0);
    if (!mem.p) { std::fprintf(stderr, "bw_iq_rows: cannot allocate %.1f GiB\n", gib); return 1; }
    {   // random weights, every block's fp16 scale a small finite value (0x2e66 = ~0.1); first touch spread over 8 threads
        std::vector<std::thread> th;
        for (int t = 0; t < 8; ++t)
            th.emplace_back([&, t] {
                Rng r((uint64_t) seed * 1000 + (uint64_t) t);
                const size_t b0 = nblob * (size_t) t / 8, b1 = nblob * (size_t) (t + 1) / 8;
                for (size_t b = b0; b < b1; ++b) {
                    uint64_t* w = (uint64_t*) (mem.p + b * kBlob);
                    for (size_t i = 0; i < kBlob / 8; ++i) w[i] = r.next();
                    for (size_t row = 0; row < 2 * (size_t) kFF; ++row)
                        for (int k = 0; k < kH / 256; ++k) {
                            uint8_t* d = mem.p + b * kBlob + row * kRow + (size_t) k * kBlk;
                            d[0] = 0x66; d[1] = 0x2e;
                        }
                }
            });
        for (auto& x : th) x.join();
    }
    std::vector<float> x((size_t) kH);
    {
        Rng r((uint64_t) seed + 77);
        for (auto& f : x) f = (float) ((int64_t) (r.next() % 20001) - 10000) / 10000.0f;
    }
    std::vector<uint8_t> act((size_t) (kH / 256) * 292);
    cpu::q8k_quant_avx2(x.data(), act.data(), kH);

    std::printf("mode\tthreads\tplace\tpool_experts\tdistinct\tcalls\tbytes_per_call\tus_per_call_median\tus_per_call_mean\tus_per_row\tgbs_median\tgbs_mean\thash\tstatus\n");
    for (long long pe : pool_experts)
        for (const std::string& mode : modes)
            for (long long nthr : threads) {
                const int n = (int) nthr;
                const int m = mode == "dyn" ? 0 : mode == "static" ? 1 : mode == "static-ccd" ? 2 : 3;
                std::string pl = place;
                if (mode == "static") pl = "spread";
                if (mode == "static-ccd" || mode == "ccd-expert") pl = "ccdmajor";
                // ccdmajor: thread k on core k (CCD0 first), siblings beyond: express as 'ccd0' for k < per_ccd, ccd1 after
                auto cpu_of = [&](int k) -> int {
                    if (pl == "ccdmajor") {
                        if (n > 2 * topo.cores) return -2;
                        const int core = k % topo.cores, smt = k >= topo.cores ? 1 : 0;
                        return topo.cpu(core, smt);
                    }
                    return bw::place_cpu(topo, pl, k, n);
                };
                bool fits = true;
                std::vector<int> cpus((size_t) n);
                for (int k = 0; k < n; ++k) { cpus[(size_t) k] = cpu_of(k); if (cpus[(size_t) k] == -2) fits = false; }
                if (!fits) { std::printf("%s\t%d\t%s\t%lld\t%d\t0\t0\t0\t0\t0\t0\t0\t0\tplacement-too-small\n", mode.c_str(), n, pl.c_str(), pe, distinct); continue; }

                Shared S;
                S.mode = m;
                S.threads = n;
                S.ccds = topo.ccds;
                S.nb = distinct;
                S.tasks = 3 * n;
                S.act = act.data();
                std::vector<std::vector<float>> ffbuf((size_t) distinct, std::vector<float>((size_t) kFF));
                for (int e = 0; e < distinct; ++e) S.ff[e] = ffbuf[(size_t) e].data();
                bw::Barrier bar;
                bar.reset(n + 1);
                std::vector<double> ts((size_t) n), te((size_t) n);   // each worker's own start and end of a call
                std::vector<std::thread> th;
                for (int k = 0; k < n; ++k)
                    th.emplace_back([&, k] {
                        bw::pin_this_thread(cpus[(size_t) k]);
                        for (;;) {
                            bar.wait();
                            if (S.quit.load(std::memory_order_acquire)) return;
                            ts[(size_t) k] = bw::now_s();
                            do_work(S, k);
                            te[(size_t) k] = bw::now_s();
                            bar.wait();
                        }
                    });
                Rng rng((uint64_t) seed);
                std::vector<double> us;
                us.reserve((size_t) calls);
                uint64_t hash = 1469598103934665603ull;
                const size_t span = pe > 0 ? (size_t) (std::min<long long>(pe, (long long) nblob)) : nblob;
                const int warm = (std::max)(20, calls / 10);
                for (int c = 0; c < warm + calls; ++c) {
                    for (int e = 0; e < distinct; ++e) {
                        size_t b;
                        for (;;) {   // distinct blobs inside one call
                            b = (size_t) (rng.next() % span);
                            bool dup = false;
                            for (int q = 0; q < e; ++q) if (S.blob[q] == mem.p + b * kBlob) dup = true;
                            if (!dup || span <= (size_t) distinct) break;
                        }
                        S.blob[e] = mem.p + b * kBlob;
                    }
                    S.head.store(0, std::memory_order_relaxed);
                    bar.wait(false);
                    bar.wait(false);
                    const double t0 = *std::min_element(ts.begin(), ts.end()), t1 = *std::max_element(te.begin(), te.end());
                    if (c >= warm) us.push_back((t1 - t0) * 1e6);
                    if (c >= warm && c < warm + 8) for (int e = 0; e < distinct; ++e) hash = fnv(S.ff[e], (size_t) kFF, hash);
                }
                S.quit.store(true, std::memory_order_release);
                bar.wait(false);
                for (auto& t : th) t.join();
                std::vector<double> sorted = us;
                std::sort(sorted.begin(), sorted.end());
                double mean = 0;
                for (double v : us) mean += v;
                mean /= (double) us.size();
                const double med = sorted[sorted.size() / 2];
                const double bytes = (double) distinct * (double) kBlob;
                std::printf("%s\t%d\t%s\t%lld\t%d\t%d\t%.0f\t%.1f\t%.1f\t%.4f\t%.2f\t%.2f\t%016llx\tok\n", mode.c_str(), n, pl.c_str(), pe, distinct,
                            calls, bytes, med, mean, med / (double) (distinct * kFF), bytes / (med * 1e-6) / 1e9, bytes / (mean * 1e-6) / 1e9,
                            (unsigned long long) hash);
                std::fflush(stdout);
            }
    return 0;
}
