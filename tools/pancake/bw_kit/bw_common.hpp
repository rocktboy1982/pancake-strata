// tools/pancake/bw_kit/bw_common.hpp - shared helpers of the bandwidth measurement kit (MOD_PLAN.md section 5 item 61):
// pinned threads on a Zen 3 layout (SMT sibling of cpu i is cpu i + smt_stride, a CCD is `cores / ccds` physical cores), page-size controlled
// allocation (2 MiB huge pages through madvise or 4 KiB), a spin barrier, a read-only streaming loop with a prefetch distance.
// Header only, no dependency beyond the C++17 library, so the HIP programs of the kit include it as well.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define BW_X86 1
#endif

#if defined(__GNUC__) && !defined(_MSC_VER)
#define BW_AVX2 __attribute__((target("avx2")))
#else
#define BW_AVX2
#endif

namespace bw {

inline double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline std::vector<std::string> split(const std::string& s, char c = ',') {
    std::vector<std::string> out;
    size_t a = 0;
    while (a <= s.size()) {
        const size_t b = s.find(c, a);
        out.push_back(s.substr(a, b == std::string::npos ? std::string::npos : b - a));
        if (b == std::string::npos) break;
        a = b + 1;
    }
    return out;
}
inline std::vector<long long> split_ll(const std::string& s) {
    std::vector<long long> v;
    for (auto& t : split(s)) if (!t.empty()) v.push_back(std::atoll(t.c_str()));
    return v;
}

// ---- topology: 'cores' physical cores in `ccds` groups of cores/ccds; logical cpu of (core, smt) = core + smt * smt_stride (Linux 5950X: stride 16).
// On Windows the two logical processors of a core are adjacent: win_adjacent uses core * 2 + smt.
struct Topo {
    int cores = 16, ccds = 2, smt_stride = 16;
    bool win_adjacent = false;
    int per_ccd() const { return cores / ccds; }
    int cpu(int core, int smt) const { return win_adjacent ? core * 2 + smt : core + smt * smt_stride; }
};

// placement of thread k of n:
//   spread : one thread per core, alternating CCD0, CCD1 (k even -> CCD0), siblings only beyond `cores` threads
//   ccd0   : only CCD0: its cores, then its siblings (max 2 * cores/ccds threads)
//   ccd1   : the same on CCD1
//   smt    : the siblings pair up: n threads use n/2 cores (alternating CCDs) with both hardware threads each
//   none   : not pinned
// returns -1 for 'not pinned', -2 when the placement cannot take that many threads
inline int place_cpu(const Topo& t, const std::string& p, int k, int n) {
    const int pc = t.per_ccd();
    if (p == "none") return -1;
    if (p == "spread") {
        if (n > 2 * t.cores) return -2;
        const int smt = k >= t.cores ? 1 : 0, kk = k % t.cores;
        const int ccd = kk % t.ccds, idx = kk / t.ccds;
        return t.cpu(ccd * pc + idx, smt);
    }
    if (p == "ccd0" || p == "ccd1") {
        if (n > 2 * pc) return -2;
        const int ccd = p == "ccd0" ? 0 : 1 % t.ccds;
        const int smt = k >= pc ? 1 : 0, kk = k % pc;
        return t.cpu(ccd * pc + kk, smt);
    }
    if (p == "smt") {
        if (n > 2 * t.cores) return -2;
        const int core_k = k / 2, smt = k % 2;
        const int ccd = core_k % t.ccds, idx = core_k / t.ccds;
        return t.cpu(ccd * pc + idx, smt);
    }
    return -1;
}

inline void pin_this_thread(int cpu) {
    if (cpu < 0) return;
#if defined(_WIN32)
    if (cpu < 64) SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1 << cpu);
#else
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(cpu, &s);
    pthread_setaffinity_np(pthread_self(), sizeof s, &s);
#endif
}

// ---- memory with a page-size choice
struct Mem {
    uint8_t* p = nullptr;
    size_t bytes = 0;
    bool huge_request = false;
};

inline double anon_huge_kib() {
#if defined(__linux__)
    std::FILE* f = std::fopen("/proc/self/smaps_rollup", "r");
    if (!f) return 0;
    char line[256];
    double kb = 0;
    while (std::fgets(line, sizeof line, f)) {
        if (std::strncmp(line, "AnonHugePages:", 14) == 0) { kb = std::atof(line + 14); break; }
    }
    std::fclose(f);
    return kb;
#else
    return 0;
#endif
}

// 2 MiB aligned, so a huge page can back it; huge = madvise(MADV_HUGEPAGE), else MADV_NOHUGEPAGE (4 KiB pages)
inline Mem mem_alloc(size_t bytes, bool huge) {
    Mem m;
    m.bytes = bytes;
    m.huge_request = huge;
    const size_t two = (size_t) 2 << 20;
    const size_t map_bytes = (bytes + two - 1) / two * two + two;
#if defined(_WIN32)
    uint8_t* r = (uint8_t*) VirtualAlloc(nullptr, map_bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    m.p = r ? (uint8_t*) (((uintptr_t) r + two - 1) & ~(uintptr_t) (two - 1)) : nullptr;
#else
    void* r = mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (r == MAP_FAILED) r = nullptr;
    if (r) {
        uint8_t* a = (uint8_t*) (((uintptr_t) r + two - 1) & ~(uintptr_t) (two - 1));
#if defined(MADV_HUGEPAGE)
        madvise(a, bytes, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
#endif
        m.p = a;
    }
#endif
    return m;
}

// ---- spin barrier
struct Barrier {
    std::atomic<int> count{0}, gen{0};
    int n = 1;
    void reset(int threads) { n = threads; count = 0; gen = 0; }
    // spin = false: the waiting thread yields instead of burning a core (the coordinating thread, so it never steals a CPU from a pinned worker)
    void wait(bool spin = true) {
        const int g = gen.load(std::memory_order_acquire);
        if (count.fetch_add(1, std::memory_order_acq_rel) + 1 == n) {
            count.store(0, std::memory_order_relaxed);
            gen.fetch_add(1, std::memory_order_acq_rel);
        } else {
            while (gen.load(std::memory_order_acquire) == g) {
                if (!spin) { std::this_thread::yield(); continue; }
#if defined(BW_X86)
                _mm_pause();
#endif
            }
        }
    }
};

#if defined(BW_X86)
// read-only stream of [p, p + n): 4 independent 32 B accumulators, 128 B per step.  load: 0 normal, 1 movntdqa (stream_load), 2 normal loads + prefetchnta
// pf: software prefetch distance in bytes ahead of the load (0 = none); the hint is T0 except in load mode 2.
BW_AVX2 inline uint64_t read_stream(const uint8_t* p, size_t n, int load, int pf) {
    __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
    const uint8_t* e = p + n;
    for (; p + 128 <= e; p += 128) {
        if (pf > 0) {
            if (load == 2) { _mm_prefetch((const char*) p + pf, _MM_HINT_NTA); _mm_prefetch((const char*) p + pf + 64, _MM_HINT_NTA); }
            else { _mm_prefetch((const char*) p + pf, _MM_HINT_T0); _mm_prefetch((const char*) p + pf + 64, _MM_HINT_T0); }
        }
        __m256i v0, v1, v2, v3;
        if (load == 1) {
            v0 = _mm256_stream_load_si256((const __m256i*) p);
            v1 = _mm256_stream_load_si256((const __m256i*) (p + 32));
            v2 = _mm256_stream_load_si256((const __m256i*) (p + 64));
            v3 = _mm256_stream_load_si256((const __m256i*) (p + 96));
        } else {
            v0 = _mm256_load_si256((const __m256i*) p);
            v1 = _mm256_load_si256((const __m256i*) (p + 32));
            v2 = _mm256_load_si256((const __m256i*) (p + 64));
            v3 = _mm256_load_si256((const __m256i*) (p + 96));
        }
        a0 = _mm256_add_epi64(a0, v0); a1 = _mm256_add_epi64(a1, v1);
        a2 = _mm256_add_epi64(a2, v2); a3 = _mm256_add_epi64(a3, v3);
    }
    a0 = _mm256_add_epi64(_mm256_add_epi64(a0, a1), _mm256_add_epi64(a2, a3));
    alignas(32) uint64_t t[4];
    _mm256_store_si256((__m256i*) t, a0);
    return t[0] + t[1] + t[2] + t[3];
}

// copy s -> d, nt = non-temporal stores
BW_AVX2 inline void copy_stream(const uint8_t* s, uint8_t* d, size_t n, int nt, int pf) {
    for (size_t i = 0; i + 128 <= n; i += 128) {
        if (pf > 0) { _mm_prefetch((const char*) s + i + pf, _MM_HINT_T0); _mm_prefetch((const char*) s + i + pf + 64, _MM_HINT_T0); }
        const __m256i v0 = _mm256_load_si256((const __m256i*) (s + i));
        const __m256i v1 = _mm256_load_si256((const __m256i*) (s + i + 32));
        const __m256i v2 = _mm256_load_si256((const __m256i*) (s + i + 64));
        const __m256i v3 = _mm256_load_si256((const __m256i*) (s + i + 96));
        if (nt) {
            _mm256_stream_si256((__m256i*) (d + i), v0); _mm256_stream_si256((__m256i*) (d + i + 32), v1);
            _mm256_stream_si256((__m256i*) (d + i + 64), v2); _mm256_stream_si256((__m256i*) (d + i + 96), v3);
        } else {
            _mm256_store_si256((__m256i*) (d + i), v0); _mm256_store_si256((__m256i*) (d + i + 32), v1);
            _mm256_store_si256((__m256i*) (d + i + 64), v2); _mm256_store_si256((__m256i*) (d + i + 96), v3);
        }
    }
    if (nt) _mm_sfence();
}
#endif

}  // namespace bw
