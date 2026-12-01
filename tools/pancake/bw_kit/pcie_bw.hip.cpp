// tools/pancake/bw_kit/pcie_bw.hip.cpp - bandwidth kit (c) PCIe and (d) combined DRAM + PCIe.  Standalone HIP program, no model.
//
// Build on the box (ROCm; gfx1100):
//   hipcc -O2 -std=c++17 --offload-arch=gfx1100 -o pcie_bw pcie_bw.hip.cpp -lpthread
//   add -DPCIE_BATCH=1 to also build the hipMemcpyBatchAsync variant (HIP 7.15 and later; if the build says the type or call is unknown, leave it out)
// The SDMA engine is chosen by the ENVIRONMENT of the process, so run the same command with HSA_ENABLE_SDMA=1 (default) and HSA_ENABLE_SDMA=0 (blit kernels);
// every row records the value it ran under.
//
//   pcie_bw --mode sizes   [--dir h2d,d2h] [--host engine,hostalloc,reg2m,reg4k,pageable]   (engine = hipHostMalloc Mapped|Portable, the engine's arena) [--streams 1,2,4] [--compute none|alu|vram]
//                          [--min 4096 --max 1073741824 --total-mib 1024 --reps 5]
//       transfer size sweep: copies of one size issued back to back (a size sweep of bytes 4 KiB .. 1 GiB), one process per host kind and stream count
//   pcie_bw --mode slots   [--slot-bytes 1408000] [--n-slots 1,4,8,16] [--variants loop1,loop2,loop4,batch,contig,gather] [--compute none|alu|vram]
//                          [--iters 400] [--pattern random|seq] [--host engine] [--check 1]
//       the engine's expert upload pattern: a window = n_slots copies of one expert blob (default 1,408,000 bytes: IQ2_XS gate/up 2 x 640 x 740 B plus the Q2_0 down
//       2560 x 10 x 18 B) from n distinct addresses of a multi-GiB pinned arena into consecutive device slots, then wait for all (the graph waits for flag B).
//       loopK = one hipMemcpyAsync per blob round-robin over K streams (the engine: loop1, mode 0 of STRATA_DMA_BATCH); batch = one hipMemcpyBatchAsync (needs -DPCIE_BATCH=1; batch-ce adds hipMemcpyFlagExtPreferCE, batch-ovl hipMemcpyFlagPreferOverlapWithCompute: HIP 10.x headers);
//       contig = ONE copy of n_slots * slot_bytes from consecutive arena bytes (the best a staged layout could do); gather = the CPU copies the n blobs into a
//       pinned staging block, then one hipMemcpyAsync (the CPU copy is inside the window time).
//       --check 1 copies the first window back and compares every slot with its source blob (loop and batch variants): the row says check=bytes-equal or check=MISMATCH.
//   pcie_bw --mode combined [--cpu-threads 8,16] [--place spread|ccd0] [--secs 2] [--slot-bytes 1408000] [--n-slots 8]
//       (d) the CPU streams the 4 GiB host buffer with N pinned threads while H2D windows run from a pinned arena: three phases (cpu alone, h2d alone, both) per N.
// Output: one TSV row per configuration, header first.
//   test dir variant host_kind streams copy_bytes copies_per_window compute sdma gbs_best gbs_median window_us_med window_us_p95 issue_us_med extra status
// For combined, 'extra' = 'phase=cpu|h2d|both;cpu_threads=N;cpu_gbs=...;h2d_gbs=...'.
#include "bw_common.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <functional>
#include <random>

#define HC(x)                                                                                                    \
    do {                                                                                                         \
        const hipError_t e_ = (x);                                                                               \
        if (e_ != hipSuccess) {                                                                                  \
            std::fprintf(stderr, "pcie_bw: %s failed at line %d: %s\n", #x, __LINE__, hipGetErrorString(e_));     \
            std::exit(1);                                                                                        \
        }                                                                                                        \
    } while (0)

namespace {

const char* g_sdma = "default";

// ---- a kernel that keeps the GPU busy until a host-mapped flag is raised (so the copies run beside real compute / VRAM traffic)
__global__ void spin_alu(const volatile int* stop, float* sink) {
    float a = 1.0f + threadIdx.x * 1e-6f, b = 0.999f;
    for (;;) {
        for (int i = 0; i < 4096; ++i) { a = fmaf(a, b, 1e-7f); b = fmaf(b, a, 1e-7f); }
        if (*stop != 0) break;
    }
    if (a == 12345.f) sink[0] = a + b;
}
__global__ void spin_vram(const volatile int* stop, float4* buf, size_t n4) {
    const size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x, stride = (size_t) gridDim.x * blockDim.x;
    float4 acc = make_float4(0, 0, 0, 0);
    for (;;) {
        for (size_t i = tid; i < n4; i += stride) {
            float4 v = buf[i];
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            buf[i] = make_float4(acc.x, v.y, v.z, v.w);   // read + write: 2 x bytes of VRAM traffic
        }
        if (*stop != 0) break;
    }
}

struct Compute {
    std::string kind = "none";
    volatile int* h_stop = nullptr;
    int* d_stop = nullptr;
    hipStream_t s = nullptr;
    float* sink = nullptr;
    void* vbuf = nullptr;
    void start(const std::string& k) {
        kind = k;
        if (k == "none") return;
        int cus = 0;
        HC(hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, 0));
        HC(hipHostMalloc((void**) &h_stop, sizeof(int), hipHostMallocMapped));
        *h_stop = 0;
        HC(hipHostGetDevicePointer((void**) &d_stop, (void*) h_stop, 0));
        HC(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
        HC(hipMalloc((void**) &sink, 64));
        if (k == "alu") spin_alu<<<cus * 4, 256, 0, s>>>(d_stop, sink);
        else {
            const size_t bytes = (size_t) 1 << 30;
            HC(hipMalloc(&vbuf, bytes));
            HC(hipMemset(vbuf, 0, bytes));
            spin_vram<<<cus * 8, 256, 0, s>>>(d_stop, (float4*) vbuf, bytes / 16);
        }
        HC(hipGetLastError());
    }
    void stop() {
        if (kind == "none") return;
        *h_stop = 1;
        HC(hipStreamSynchronize(s));
        HC(hipStreamDestroy(s));
        HC(hipFree(sink));
        if (vbuf) HC(hipFree(vbuf));
        HC(hipHostFree((void*) h_stop));
        kind = "none";
        vbuf = nullptr;
    }
};

// ---- host buffers of the kinds the engine and the snapshot restore use
struct HostBuf {
    std::string kind;
    void* p = nullptr;
    size_t bytes = 0;
    bool registered = false;
};

HostBuf host_alloc(const std::string& kind, size_t bytes) {
    HostBuf h;
    h.kind = kind;
    h.bytes = bytes;
    if (kind == "hostalloc") {
        HC(hipHostMalloc(&h.p, bytes, hipHostMallocDefault));
    } else if (kind == "engine") {   // what FileExpertSource allocates for the resident complement (cudaHostAlloc Mapped | Portable)
        HC(hipHostMalloc(&h.p, bytes, hipHostMallocMapped | hipHostMallocPortable));
    } else if (kind == "reg2m" || kind == "reg4k" || kind == "pageable" || kind == "pageable2m") {
        const bool huge = kind == "reg2m" || kind == "pageable2m";
        bw::Mem m = bw::mem_alloc(bytes, huge);
        if (!m.p) { std::fprintf(stderr, "pcie_bw: cannot allocate %zu bytes\n", bytes); std::exit(1); }
        std::memset(m.p, 0x3c, bytes);
        h.p = m.p;
        if (kind == "reg2m" || kind == "reg4k") { HC(hipHostRegister(h.p, bytes, hipHostRegisterDefault)); h.registered = true; }
    } else {
        std::fprintf(stderr, "pcie_bw: unknown host kind %s\n", kind.c_str());
        std::exit(2);
    }
    if (kind == "hostalloc" || kind == "engine") std::memset(h.p, 0x3c, bytes);
    return h;
}

double pct(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[(size_t) ((double) (v.size() - 1) * q)];
}

void print_row(const char* test, const char* dir, const std::string& variant, const std::string& host, int streams, size_t copy_bytes, int per_window,
               const std::string& compute, double gbs_best, double gbs_med, double w_med, double w_p95, double issue_med, const std::string& extra,
               const char* status = "ok") {
    std::printf("%s\t%s\t%s\t%s\t%d\t%zu\t%d\t%s\t%s\t%.2f\t%.2f\t%.1f\t%.1f\t%.1f\t%s\t%s\n", test, dir, variant.c_str(), host.c_str(), streams, copy_bytes,
                per_window, compute.c_str(), g_sdma, gbs_best, gbs_med, w_med, w_p95, issue_med, extra.empty() ? "-" : extra.c_str(), status);
    std::fflush(stdout);
}

struct Args {
    std::string mode = "sizes";
    std::vector<std::string> dir{"h2d", "d2h"}, host{"engine", "hostalloc", "reg2m", "reg4k", "pageable"}, variants{"loop1", "loop2", "loop4", "batch", "batch-ce", "batch-ovl", "contig", "gather"};
    std::vector<long long> streams{1, 2, 4}, nslots{1, 4, 8, 16}, cpu_threads{8, 16};
    std::string compute = "none", pattern = "random", place = "spread";
    size_t min_b = 4096, max_b = (size_t) 1 << 30, slot_bytes = 1408000;
    long long total_mib = 1024;
    int reps = 5, iters = 400, check = 0;
    double secs = 2.0, arena_gib = 2.0, cpu_gib = 4.0;
    bw::Topo topo;
};

// ---------------------------------------------------------------- sizes
void mode_sizes(const Args& a) {
    const size_t maxb = a.max_b;
    void* dev = nullptr;
    HC(hipMalloc(&dev, maxb));
    Compute comp;
    comp.start(a.compute);
    for (const std::string& hk : a.host) {
        HostBuf hb = host_alloc(hk, maxb);
        for (const std::string& dir : a.dir)
            for (long long ns : a.streams) {
                std::vector<hipStream_t> st((size_t) ns);
                for (auto& s : st) HC(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
                for (size_t sz = a.min_b; sz <= maxb; sz *= 4) {
                    const long long copies = (std::max<long long>)(1, (std::min<long long>)(20000, (a.total_mib << 20) / (long long) sz));
                    std::vector<double> gbs;
                    for (int r = 0; r < a.reps + 1; ++r) {
                        const double t0 = bw::now_s();
                        for (long long c = 0; c < copies; ++c) {
                            // distinct offsets inside the buffer so the copies do not all hit the same pages
                            const size_t off = (size_t) ((c * (long long) sz) % (long long) (maxb - sz + 1)) & ~(size_t) 63;
                            if (dir == "h2d") HC(hipMemcpyAsync((char*) dev + off, (char*) hb.p + off, sz, hipMemcpyHostToDevice, st[(size_t) (c % ns)]));
                            else HC(hipMemcpyAsync((char*) hb.p + off, (char*) dev + off, sz, hipMemcpyDeviceToHost, st[(size_t) (c % ns)]));
                        }
                        for (auto& s : st) HC(hipStreamSynchronize(s));
                        const double t1 = bw::now_s();
                        if (r > 0) gbs.push_back((double) copies * (double) sz / (t1 - t0) / 1e9);
                    }
                    std::vector<double> sorted = gbs;
                    std::sort(sorted.begin(), sorted.end());
                    const double med = pct(gbs, 0.5);
                    print_row("sizes", dir.c_str(), "stream-loop", hk, (int) ns, sz, (int) copies, a.compute, sorted.back(), med,
                              (double) sz / (med * 1e3), 0, 0, "");   // window = one copy, in us at the median rate
                }
                for (auto& s : st) HC(hipStreamDestroy(s));
            }
        if (hb.registered) HC(hipHostUnregister(hb.p));
        else if (hk == "hostalloc" || hk == "engine") HC(hipHostFree(hb.p));
    }
    comp.stop();
    HC(hipFree(dev));
}

// ---------------------------------------------------------------- slots
void mode_slots(const Args& a) {
    const size_t arena_bytes = (size_t) (a.arena_gib * 1024.0 * 1024.0 * 1024.0);
    const size_t S = a.slot_bytes;
    const size_t nslot_arena = arena_bytes / S;
    const int max_n = (int) *std::max_element(a.nslots.begin(), a.nslots.end());
    HostBuf arena = host_alloc(a.host.empty() ? "engine" : a.host[0], arena_bytes);
    HostBuf stage = host_alloc("hostalloc", (size_t) max_n * S);
    void* dev = nullptr;
    HC(hipMalloc(&dev, (size_t) max_n * S));
    std::vector<hipStream_t> st(4);
    for (auto& s : st) HC(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    Compute comp;
    comp.start(a.compute);
    std::mt19937_64 rng(12345);
    for (const std::string& var : a.variants)
        for (long long n : a.nslots) {
            int nstreams = 1;
            if (var == "loop2") nstreams = 2;
            if (var == "loop4") nstreams = 4;
            if (var.rfind("batch", 0) == 0) {
#if !defined(PCIE_BATCH)
                print_row("slots", "h2d", var, arena.kind, 1, S, (int) n, a.compute, 0, 0, 0, 0, 0, "", "skipped (build without -DPCIE_BATCH=1)");
                continue;
#endif
            }
            std::vector<double> win, iss;
            bool check_ok = true, check_done = false;
            for (int it = 0; it < a.iters + 20; ++it) {
                std::vector<size_t> pick((size_t) n);
                if (a.pattern == "seq") {
                    const size_t s0 = (size_t) (rng() % (nslot_arena - (size_t) n));
                    for (long long i = 0; i < n; ++i) pick[(size_t) i] = s0 + (size_t) i;
                } else {
                    for (long long i = 0; i < n; ++i) {
                        for (;;) {
                            const size_t c = (size_t) (rng() % nslot_arena);
                            if (std::find(pick.begin(), pick.begin() + i, c) == pick.begin() + i) { pick[(size_t) i] = c; break; }
                        }
                    }
                }
                const double t0 = bw::now_s();
                if (var == "contig") {
                    const size_t s0 = (size_t) (rng() % (nslot_arena - (size_t) n));
                    HC(hipMemcpyAsync(dev, (char*) arena.p + s0 * S, (size_t) n * S, hipMemcpyHostToDevice, st[0]));
                } else if (var == "gather") {
                    for (long long i = 0; i < n; ++i) std::memcpy((char*) stage.p + (size_t) i * S, (char*) arena.p + pick[(size_t) i] * S, S);
                    HC(hipMemcpyAsync(dev, stage.p, (size_t) n * S, hipMemcpyHostToDevice, st[0]));
                } else if (var.rfind("batch", 0) == 0) {
#if defined(PCIE_BATCH)
                    std::vector<void*> d((size_t) n), s((size_t) n);
                    std::vector<size_t> sz((size_t) n, S);
                    for (long long i = 0; i < n; ++i) { d[(size_t) i] = (char*) dev + (size_t) i * S; s[(size_t) i] = (char*) arena.p + pick[(size_t) i] * S; }
                    hipMemcpyAttributes attr{};
                    attr.srcAccessOrder = hipMemcpySrcAccessOrderStream;
                    if (var == "batch-ce") attr.flags = hipMemcpyFlagExtPreferCE;   // HIP 10.2: prefer the copy engine (SDMA) over a blit kernel
                    if (var == "batch-ovl") attr.flags = hipMemcpyFlagPreferOverlapWithCompute;
                    size_t attr_idx = 0, fail = 0;
                    HC(hipMemcpyBatchAsync(d.data(), s.data(), sz.data(), (size_t) n, &attr, &attr_idx, 1, &fail, st[0]));
#endif
                } else {
                    for (long long i = 0; i < n; ++i)
                        HC(hipMemcpyAsync((char*) dev + (size_t) i * S, (char*) arena.p + pick[(size_t) i] * S, S, hipMemcpyHostToDevice, st[(size_t) (i % nstreams)]));
                }
                const double t_issue = bw::now_s();
                for (int k = 0; k < nstreams; ++k) HC(hipStreamSynchronize(st[(size_t) k]));
                const double t1 = bw::now_s();
                if (it >= 20) { win.push_back((t1 - t0) * 1e6); iss.push_back((t_issue - t0) * 1e6); }
                if (a.check && it == 0 && (var.rfind("loop", 0) == 0 || var.rfind("batch", 0) == 0)) {   // the slots must hold the picked blobs, byte for byte
                    std::vector<char> back((size_t) n * S);
                    HC(hipMemcpy(back.data(), dev, (size_t) n * S, hipMemcpyDeviceToHost));
                    for (long long i = 0; i < n; ++i)
                        if (std::memcmp(back.data() + (size_t) i * S, (char*) arena.p + pick[(size_t) i] * S, S) != 0) check_ok = false;
                    check_done = true;
                }
            }
            const double med = pct(win, 0.5), p95 = pct(win, 0.95), best = pct(win, 0.0);
            const double bytes = (double) n * (double) S;
            print_row("slots", "h2d", var, arena.kind, nstreams, S, (int) n, a.compute, bytes / (best * 1e-6) / 1e9, bytes / (med * 1e-6) / 1e9, med, p95, pct(iss, 0.5),
                      check_done ? (check_ok ? "check=bytes-equal" : "check=MISMATCH") : "", check_done && !check_ok ? "DATA MISMATCH" : "ok");
        }
    comp.stop();
}

// ---------------------------------------------------------------- combined
struct CpuLoad {
    std::vector<std::thread> th;
    std::atomic<bool> stop{false}, go{false};
    std::atomic<uint64_t> bytes{0};
    void start(const Args& a, const bw::Mem& buf, int n) {
        stop = false;
        go = false;
        bytes = 0;
        for (int k = 0; k < n; ++k)
            th.emplace_back([&, k, n] {
                bw::pin_this_thread(bw::place_cpu(a.topo, a.place, k, n));
                const size_t per = (buf.bytes / (size_t) n) & ~(size_t) 4095;
                const uint8_t* p = buf.p + per * (size_t) k;
                uint64_t acc = 0;
                while (!go.load(std::memory_order_acquire)) {}
                while (!stop.load(std::memory_order_relaxed)) {
                    acc += bw::read_stream(p, per, 0, 0);
                    bytes.fetch_add(per, std::memory_order_relaxed);
                }
                if (acc == 0x1234567) std::fprintf(stderr, "x\n");
            });
    }
    void finish() {
        stop = true;
        for (auto& t : th) t.join();
        th.clear();
    }
};

void mode_combined(const Args& a) {
    const size_t S = a.slot_bytes;
    const int n = (int) a.nslots.front();
    const size_t arena_bytes = (size_t) (a.arena_gib * 1024.0 * 1024.0 * 1024.0);
    HostBuf arena = host_alloc("engine", arena_bytes);
    void* dev = nullptr;
    HC(hipMalloc(&dev, (size_t) n * S));
    hipStream_t st;
    HC(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
    bw::Mem cbuf = bw::mem_alloc((size_t) (a.cpu_gib * 1024.0 * 1024.0 * 1024.0), true);
    if (!cbuf.p) { std::fprintf(stderr, "pcie_bw: no memory for the CPU buffer\n"); std::exit(1); }
    std::memset(cbuf.p, 0x5a, cbuf.bytes);
    std::mt19937_64 rng(777);
    const size_t nslot_arena = arena_bytes / S;
    auto h2d_for = [&](double secs, uint64_t& copied, std::vector<double>& win) {
        const double t_end = bw::now_s() + secs;
        while (bw::now_s() < t_end) {
            const double t0 = bw::now_s();
            for (int i = 0; i < n; ++i)
                HC(hipMemcpyAsync((char*) dev + (size_t) i * S, (char*) arena.p + (size_t) (rng() % nslot_arena) * S, S, hipMemcpyHostToDevice, st));
            HC(hipStreamSynchronize(st));
            win.push_back((bw::now_s() - t0) * 1e6);
            copied += (uint64_t) n * S;
        }
    };
    {   // warm
        uint64_t c = 0;
        std::vector<double> w;
        h2d_for(0.3, c, w);
    }
    for (long long nt : a.cpu_threads) {
        for (const char* phase : {"cpu", "h2d", "both"}) {
            CpuLoad cl;
            const bool do_cpu = std::strcmp(phase, "h2d") != 0, do_h2d = std::strcmp(phase, "cpu") != 0;
            uint64_t copied = 0;
            std::vector<double> win;
            if (do_cpu) cl.start(a, cbuf, (int) nt);
            const double t0 = bw::now_s();
            if (do_cpu) cl.go = true;
            if (do_h2d) h2d_for(a.secs, copied, win);
            else std::this_thread::sleep_for(std::chrono::duration<double>(a.secs));
            const double t1 = bw::now_s();
            uint64_t cb = 0;
            if (do_cpu) { cb = cl.bytes.load(); cl.finish(); }
            const double cpu_gbs = (double) cb / (t1 - t0) / 1e9, h2d_gbs = (double) copied / (t1 - t0) / 1e9;
            char extra[200];
            std::snprintf(extra, sizeof extra, "phase=%s;cpu_threads=%lld;cpu_gbs=%.2f;h2d_gbs=%.2f", phase, nt, do_cpu ? cpu_gbs : 0.0, do_h2d ? h2d_gbs : 0.0);
            print_row("combined", "h2d", "loop1", "engine", 1, S, n, "none", do_h2d ? h2d_gbs : cpu_gbs, do_h2d ? h2d_gbs : cpu_gbs, pct(win, 0.5), pct(win, 0.95), 0,
                      extra);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    Args a;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i];
        const char* v = argv[i + 1];
        if (k == "--mode") a.mode = v;
        else if (k == "--dir") a.dir = bw::split(v);
        else if (k == "--host") a.host = bw::split(v);
        else if (k == "--variants") a.variants = bw::split(v);
        else if (k == "--streams") a.streams = bw::split_ll(v);
        else if (k == "--n-slots") a.nslots = bw::split_ll(v);
        else if (k == "--cpu-threads") a.cpu_threads = bw::split_ll(v);
        else if (k == "--compute") a.compute = v;
        else if (k == "--pattern") a.pattern = v;
        else if (k == "--place") a.place = v;
        else if (k == "--min") a.min_b = (size_t) std::atoll(v);
        else if (k == "--max") a.max_b = (size_t) std::atoll(v);
        else if (k == "--slot-bytes") a.slot_bytes = (size_t) std::atoll(v);
        else if (k == "--total-mib") a.total_mib = std::atoll(v);
        else if (k == "--reps") a.reps = std::atoi(v);
        else if (k == "--iters") a.iters = std::atoi(v);
        else if (k == "--check") a.check = std::atoi(v);
        else if (k == "--secs") a.secs = std::atof(v);
        else if (k == "--arena-gib") a.arena_gib = std::atof(v);
        else if (k == "--cpu-gib") a.cpu_gib = std::atof(v);
        else if (k == "--cores") a.topo.cores = std::atoi(v);
        else if (k == "--ccds") a.topo.ccds = std::atoi(v);
        else if (k == "--smt-stride") a.topo.smt_stride = std::atoi(v);
        else { std::fprintf(stderr, "pcie_bw: unknown option %s\n", k.c_str()); return 2; }
    }
    if (const char* e = std::getenv("HSA_ENABLE_SDMA")) g_sdma = e;
    int ndev = 0;
    HC(hipGetDeviceCount(&ndev));
    if (ndev < 1) { std::fprintf(stderr, "pcie_bw: no GPU\n"); return 1; }
    HC(hipSetDevice(0));
    std::printf("test\tdir\tvariant\thost_kind\tstreams\tcopy_bytes\tcopies_per_window\tcompute\tsdma\tgbs_best\tgbs_median\twindow_us_med\twindow_us_p95\tissue_us_med\textra\tstatus\n");
    if (a.mode == "sizes") mode_sizes(a);
    else if (a.mode == "slots") mode_slots(a);
    else if (a.mode == "combined") mode_combined(a);
    else { std::fprintf(stderr, "pcie_bw: unknown mode %s\n", a.mode.c_str()); return 2; }
    return 0;
}
