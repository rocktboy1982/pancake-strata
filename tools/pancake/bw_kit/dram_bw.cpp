// tools/pancake/bw_kit/dram_bw.cpp - bandwidth kit (a): DRAM read / copy bandwidth, STREAM style, standalone (no model, no GPU).
//
// Build (Linux box):  g++ -O3 -std=c++17 -pthread -o dram_bw dram_bw.cpp
// Build (Windows PC, smoke test only):  cl /O2 /EHsc /std:c++17 dram_bw.cpp
// Run on an IDLE box.  One process runs the cross product of the lists it is given and prints one TSV row per configuration:
//   dram_bw --gib 4 --threads 1,2,4,8,12,16,24,32 --place spread,ccd0,smt --pages 2m,4k --test read --load 0 --pf 0 --reps 5
// Options (lists are comma separated):
//   --gib N            buffer size per array in GiB (default 4; copy uses two arrays of N GiB)
//   --threads LIST     thread counts (default 1,2,4,8,12,16,24,32)
//   --place LIST       spread (one per core, alternating CCDs) | ccd0 | ccd1 | smt (both hardware threads of a core) | none
//   --pages LIST       2m (madvise MADV_HUGEPAGE) | 4k (MADV_NOHUGEPAGE)
//   --test LIST        read | copy | copynt (non-temporal stores)
//   --load LIST        0 normal loads | 1 movntdqa | 2 normal loads + prefetchnta (read test only)
//   --pf LIST          software prefetch distance in bytes (0 = none)
//   --reps N           timed repetitions per configuration (default 5; one more is run first and dropped)
//   --cores 16 --ccds 2 --smt-stride 16   topology (Linux 5950X defaults; --win-adjacent 1 on Windows)
// Columns: test threads place pages load pf_bytes bytes_per_rep best_gbs median_gbs min_gbs thp_mib status
// GB/s here is 1e9 bytes per second; read counts the bytes read, copy counts bytes read plus bytes written (what STREAM calls Copy).
#include "bw_common.hpp"

#include <map>

namespace {

struct Cfg {
    double gib = 4;
    std::vector<long long> threads{1, 2, 4, 8, 12, 16, 24, 32};
    std::vector<std::string> place{"spread"}, pages{"2m"}, test{"read"};
    std::vector<long long> load{0}, pf{0};
    int reps = 5;
    bw::Topo topo;
};

struct Job {
    const uint8_t* src = nullptr;
    uint8_t* dst = nullptr;
    size_t n = 0;
    int test = 0, load = 0, pf = 0;
    int cpu = -1;
};

std::vector<std::string> list_arg(const char* v) { return bw::split(v); }

}  // namespace

int main(int argc, char** argv) {
    Cfg c;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i];
        const char* v = argv[i + 1];
        if (k == "--gib") c.gib = std::atof(v);
        else if (k == "--threads") c.threads = bw::split_ll(v);
        else if (k == "--place") c.place = list_arg(v);
        else if (k == "--pages") c.pages = list_arg(v);
        else if (k == "--test") c.test = list_arg(v);
        else if (k == "--load") c.load = bw::split_ll(v);
        else if (k == "--pf") c.pf = bw::split_ll(v);
        else if (k == "--reps") c.reps = std::atoi(v);
        else if (k == "--cores") c.topo.cores = std::atoi(v);
        else if (k == "--ccds") c.topo.ccds = std::atoi(v);
        else if (k == "--smt-stride") c.topo.smt_stride = std::atoi(v);
        else if (k == "--win-adjacent") c.topo.win_adjacent = std::atoi(v) != 0;
        else { std::fprintf(stderr, "dram_bw: unknown option %s\n", k.c_str()); return 2; }
    }
    const size_t bytes = (size_t) (c.gib * 1024.0 * 1024.0 * 1024.0) & ~(size_t) 4095;
    std::printf("test\tthreads\tplace\tpages\tload\tpf_bytes\tbytes_per_rep\tbest_gbs\tmedian_gbs\tmin_gbs\tthp_mib\tstatus\n");

    for (const std::string& pg : c.pages) {
        const bool huge = pg == "2m";
        const double thp0 = bw::anon_huge_kib();
        bw::Mem src = bw::mem_alloc(bytes, huge);
        bw::Mem dst = bw::mem_alloc(bytes, huge);
        if (!src.p || !dst.p) { std::fprintf(stderr, "dram_bw: cannot allocate 2 x %.1f GiB\n", c.gib); return 1; }
        // first touch by 8 threads (no NUMA here, so who touches does not matter); fills with a pattern so no zero page is read
        {
            std::vector<std::thread> th;
            const int nt = 8;
            for (int t = 0; t < nt; ++t)
                th.emplace_back([&, t] {
                    const size_t a = bytes / nt * t, b = t == nt - 1 ? bytes : bytes / nt * (t + 1);
                    std::memset(src.p + a, 0x5a ^ (t * 17), b - a);
                    std::memset(dst.p + a, 0, b - a);
                });
            for (auto& x : th) x.join();
        }
        const double thp_mib = (bw::anon_huge_kib() - thp0) / 1024.0;

        for (const std::string& test : c.test)
            for (const std::string& pl : c.place)
                for (long long ld : c.load)
                    for (long long pfd : c.pf)
                        for (long long nthr : c.threads) {
                            if (test != "read" && ld != 0) continue;   // load mode is a read-test parameter
                            const int n = (int) nthr;
                            const char* status = "ok";
                            std::vector<Job> jobs((size_t) n);
                            bool fits = true;
                            for (int k = 0; k < n; ++k) {
                                const int cpu = bw::place_cpu(c.topo, pl, k, n);
                                if (cpu == -2) { fits = false; break; }
                                size_t per = (bytes / (size_t) n) & ~(size_t) 4095;
                                jobs[(size_t) k].src = src.p + per * (size_t) k;
                                jobs[(size_t) k].dst = dst.p + per * (size_t) k;
                                jobs[(size_t) k].n = per;
                                jobs[(size_t) k].test = test == "read" ? 0 : test == "copy" ? 1 : 2;
                                jobs[(size_t) k].load = (int) ld;
                                jobs[(size_t) k].pf = (int) pfd;
                                jobs[(size_t) k].cpu = cpu;
                            }
                            if (!fits) {
                                std::printf("%s\t%d\t%s\t%s\t%lld\t%lld\t0\t0\t0\t0\t%.0f\tplacement-too-small\n", test.c_str(), n,
                                            pl.c_str(), pg.c_str(), ld, pfd, thp_mib);
                                continue;
                            }
                            bw::Barrier bar;
                            bar.reset(n + 1);
                            std::atomic<uint64_t> sink{0};
                            std::vector<double> ts((size_t) n), te((size_t) n);   // each worker's own start and end of a run
                            std::vector<std::thread> th;
                            const int total_runs = c.reps + 1;
                            for (int k = 0; k < n; ++k)
                                th.emplace_back([&, k] {
                                    bw::pin_this_thread(jobs[(size_t) k].cpu);
                                    const Job& j = jobs[(size_t) k];
                                    uint64_t acc = 0;
                                    for (int r = 0; r < total_runs; ++r) {
                                        bar.wait();
                                        ts[(size_t) k] = bw::now_s();
#if defined(BW_X86)
                                        if (j.test == 0) acc += bw::read_stream(j.src, j.n, j.load, j.pf);
                                        else bw::copy_stream(j.src, j.dst, j.n, j.test == 2, j.pf);
#endif
                                        te[(size_t) k] = bw::now_s();
                                        bar.wait();
                                    }
                                    sink.fetch_add(acc, std::memory_order_relaxed);
                                });
                            std::vector<double> gbs;
                            double moved = 0;
                            for (auto& j : jobs) moved += (double) j.n;
                            if (test != "read") moved *= 2.0;
                            for (int r = 0; r < total_runs; ++r) {
                                bar.wait(false);
                                bar.wait(false);
                                const double t0 = *std::min_element(ts.begin(), ts.end()), t1 = *std::max_element(te.begin(), te.end());
                                if (r > 0) gbs.push_back(moved / (t1 - t0) / 1e9);
                            }
                            for (auto& t : th) t.join();
                            std::sort(gbs.begin(), gbs.end());
                            std::printf("%s\t%d\t%s\t%s\t%lld\t%lld\t%.0f\t%.2f\t%.2f\t%.2f\t%.0f\t%s\n", test.c_str(), n, pl.c_str(),
                                        pg.c_str(), ld, pfd, moved, gbs.back(), gbs[gbs.size() / 2], gbs.front(), thp_mib, status);
                            std::fflush(stdout);
                            if (sink.load() == 0x1234567812345678ull) std::fprintf(stderr, "x\n");   // keeps the reads
                        }
    }
    return 0;
}
