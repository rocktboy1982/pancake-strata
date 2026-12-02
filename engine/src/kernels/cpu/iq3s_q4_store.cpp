// src/kernels/cpu/iq3s_q4_store.cpp - STRATA_CPU_Q4REPACK (code lead I): the hot-subset store of the repacked IQ3_S gate/up rows.  A generic TU (no AVX2 flags): the
// kernel and the repack itself are iq3s_q4.cpp.  See iq3s_q4.hpp.
//
// Which experts: the CPU-evaluated ones, by use.  iq3s_q4_note counts every CPU job of an expert; from the second one it takes a free slot and queues the repack on
// ONE background thread (the repack is ~10 ms an expert, never on the decode thread).  When no slot is free, a refresh (every kRefreshEvery notes) trades the repacked
// expert with the fewest uses for the waiting one with the most, when that one has more than twice as many plus kSwapMargin.  A tier swap (iq3s_q4_invalidate) drops
// the experts whose bytes move: their slots are quarantined until the next note() from the decode thread - a pool job in flight reads its slot without a lock, and
// jobs are built and run on that thread, so at the next note no job of an earlier layer is running.
//
// Budget: floor(GiB * 2^30 / bytes of one repacked expert) slots, each allocated on first use, and no slot is allocated when MemAvailable would drop below 4 GiB.
#include "strata/kernels/cpu/iq3s_q4.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <malloc.h>
#endif

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include "strata/kernels/cpu/expert_layout.hpp"

namespace strata::kernels::cpu {

#if !defined(STRATA_IQ3S_Q4_KERNEL)
// no AVX-2 kernel in this build (not x86): the switch can never be on (cpu_avx2_ok() is false), these only keep the link closed
bool iq3s_q4_fmt_ok(const NativeFmt&) noexcept { return false; }
size_t iq3s_q4_row_bytes(int64_t) noexcept { return 0; }
size_t iq3s_q4_gu_bytes(const NativeFmt&) noexcept { return 0; }
void iq3s_q4_repack_gu(const NativeFmt&, const uint8_t*, uint8_t*) noexcept {}
void iq3s_q4_gu_rows(bool, const NativeFmt&, const uint8_t*, const void* const*, int, float* const*, int, int) {}
#endif

namespace {

constexpr uint32_t kHitsToRepack = 2;
constexpr uint32_t kRefreshEvery = 4096;
constexpr uint32_t kSwapMargin = 4;
constexpr uint64_t kReserveBytes = 4ull << 30;

uint8_t* slot_alloc(size_t n) {
#if defined(_WIN32)
    return (uint8_t*) _aligned_malloc((n + 63) & ~(size_t) 63, 64);
#else
    return (uint8_t*) std::aligned_alloc(64, (n + 63) & ~(size_t) 63);
#endif
}

// MemAvailable (bytes), 0 when unknown
uint64_t mem_available() {
#if defined(_WIN32)
    MEMORYSTATUSEX m;
    m.dwLength = sizeof m;
    return GlobalMemoryStatusEx(&m) ? (uint64_t) m.ullAvailPhys : 0;
#else
    std::FILE* fp = std::fopen("/proc/meminfo", "r");
    if (!fp) return 0;
    char line[256];
    uint64_t kb = 0;
    while (std::fgets(line, sizeof line, fp))
        if (std::sscanf(line, "MemAvailable: %llu kB", (unsigned long long*) &kb) == 1) break;
    std::fclose(fp);
    return kb * 1024;
#endif
}

struct Entry {
    const uint8_t* src = nullptr;        ///< the blob the repack was (or is being) made from
    const uint8_t* last_src = nullptr;   ///< the newest blob noted for this key
    uint8_t* data = nullptr;
    uint32_t state = 0;                  ///< 0 none, 1 being made, 2 ready
    uint32_t ver = 0;
    uint32_t hits = 0;
    NativeFmt fmt;                       ///< the layer's format (for the repack)
};
struct Req {
    uint64_t key;
    const uint8_t* src;
    uint32_t ver;
    uint8_t* slot;
    NativeFmt fmt;
};

struct Store {
    std::mutex mu;
    std::unordered_map<uint64_t, Entry> map;
    std::vector<uint8_t*> free_slots, quarantine;
    size_t slot_bytes = 0;
    int64_t max_slots = 0, allocated = 0, ready = 0;
    bool announced = false;
    uint32_t since_refresh = 0;
    std::deque<Req> queue;
    std::condition_variable cv;
    std::thread worker;
    bool stop = false;
    // counters
    std::atomic<uint64_t> calls[kIq3sQ4MaxTokens + 1], blocks{0}, token_blocks{0}, ggml_calls{0};
    uint64_t notes = 0, hits = 0, repacks = 0, repack_us = 0, invalidations = 0, evictions = 0, refused = 0;
    Store() { for (auto& c : calls) c.store(0); }
    ~Store() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        if (worker.joinable()) worker.join();
    }

    void run_worker() {
        for (;;) {
            Req r;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stop || !queue.empty(); });
                if (stop) return;
                r = queue.front();
                queue.pop_front();
            }
            const auto t0 = std::chrono::steady_clock::now();
            iq3s_q4_repack_gu(r.fmt, r.src, r.slot);   // outside the lock; a swap that overwrites r.src meanwhile bumps `ver` (iq3s_q4_invalidate)
            const uint64_t us = (uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            std::lock_guard<std::mutex> lk(mu);
            auto it = map.find(r.key);
            if (it != map.end() && it->second.state == 1 && it->second.ver == r.ver) {
                it->second.data = r.slot;
                it->second.state = 2;
                ++ready;
                ++repacks;
                repack_us += us;
            } else {
                free_slots.push_back(r.slot);   // dropped while it was being made: nobody has seen this slot
            }
        }
    }

    // a slot for `need` bytes: a free one, a new one while under the budget and the RAM reserve; nullptr otherwise.  Caller holds `mu`.
    uint8_t* take_slot(size_t need) {
        if (need > slot_bytes) return nullptr;
        if (!free_slots.empty()) {
            uint8_t* p = free_slots.back();
            free_slots.pop_back();
            return p;
        }
        if (allocated >= max_slots) return nullptr;
        const uint64_t avail = mem_available();
        if (avail != 0 && avail < kReserveBytes + slot_bytes) { ++refused; return nullptr; }
        uint8_t* p = slot_alloc(slot_bytes);
        if (p == nullptr) { ++refused; return nullptr; }
        ++allocated;
        return p;
    }

    void queue_repack(uint64_t key, Entry& e, uint8_t* slot) {
        e.state = 1;
        e.src = e.last_src;
        ++e.ver;
        queue.push_back({key, e.src, e.ver, slot, e.fmt});
        if (!worker.joinable()) worker = std::thread([this] { run_worker(); });
        cv.notify_one();
    }

    void drop(Entry& e) {   // state 2 -> 0; the slot waits in quarantine.  Caller holds `mu`.
        if (e.state == 2) {
            quarantine.push_back(e.data);
            --ready;
        }
        e.data = nullptr;
        e.state = 0;
        ++e.ver;
    }

    void refresh() {   // caller holds `mu`
        if (!free_slots.empty() || allocated < max_slots) return;
        Entry* hot = nullptr;
        Entry* cold = nullptr;
        uint64_t hot_key = 0;
        for (auto& kv : map) {
            Entry& e = kv.second;
            if (e.state == 0 && e.last_src != nullptr && e.hits >= kHitsToRepack && (hot == nullptr || e.hits > hot->hits)) { hot = &e; hot_key = kv.first; }
            if (e.state == 2 && (cold == nullptr || e.hits < cold->hits)) cold = &e;
        }
        if (hot == nullptr || cold == nullptr || hot->hits <= 2 * cold->hits + kSwapMargin) return;
        drop(*cold);
        ++evictions;
        (void) hot_key;
        // the dropped slot is quarantined until the next note(): the hot one is queued then (it is still hot, it counts again)
    }
};

Store& store() { static Store s; return s; }

bool env_gib(double& v) {
    const char* s = std::getenv("STRATA_CPU_Q4REPACK");
    if (s == nullptr || s[0] == '\0') return false;
    char* end = nullptr;
    const double g = std::strtod(s, &end);
    if (end == s || !(g > 0.0)) return false;
    v = g;
    return true;
}

}  // namespace

double iq3s_q4_budget_gib() noexcept {
    static const double gib = [] {
        double v = 0;
        return env_gib(v) ? v : 0.0;
    }();
    return gib;
}

bool iq3s_q4_enabled() noexcept {
    static const bool on = iq3s_q4_budget_gib() > 0.0 && cpu_avx2_ok() && !cpu_avx512_ok() && std::getenv("STRATA_NO_IQ256") == nullptr;
    return on;
}

void iq3s_q4_count(int nt, uint64_t blocks, bool ggml_order) noexcept {
    Store& s = store();
    if (nt >= 1 && nt <= kIq3sQ4MaxTokens) s.calls[nt].fetch_add(1, std::memory_order_relaxed);
    s.blocks.fetch_add(blocks, std::memory_order_relaxed);
    s.token_blocks.fetch_add(blocks * (uint64_t) nt, std::memory_order_relaxed);
    if (ggml_order) s.ggml_calls.fetch_add(1, std::memory_order_relaxed);
}

void iq3s_q4_note(uint64_t key, const NativeFmt& f, const uint8_t* src) {
    if (!iq3s_q4_enabled() || src == nullptr || !iq3s_q4_fmt_ok(f)) return;
    Store& s = store();
    std::lock_guard<std::mutex> lk(s.mu);
    if (s.slot_bytes == 0) {   // the first IQ3_S layer fixes the slot size (every layer of a pack has the same expert shape)
        s.slot_bytes = iq3s_q4_gu_bytes(f);
        s.max_slots = (int64_t) (iq3s_q4_budget_gib() * 1073741824.0 / (double) s.slot_bytes);
    }
    if (!s.announced) {
        s.announced = true;
        std::fprintf(stderr,
                     "strata cpu: STRATA_CPU_Q4REPACK=%g: the CPU-evaluated IQ3_S experts used at least %u times get a Q4-like side copy of their gate/up rows (%.2f MiB each: %.0f%% "
                     "more than the %.2f MiB the blob holds for them), %lld slots in a %g GiB budget, never below %llu GiB of MemAvailable; the rows of up to %d tokens run on it "
                     "(bit for bit the IQ3_S rows); the blob stays the source and the fallback; one line per request\n",
                     iq3s_q4_budget_gib(), kHitsToRepack, (double) s.slot_bytes / 1048576.0,
                     100.0 * ((double) s.slot_bytes / ((double) f.gu_row * 2.0 * (double) f.n_ff) - 1.0),
                     (double) f.gu_row * 2.0 * (double) f.n_ff / 1048576.0, (long long) s.max_slots, iq3s_q4_budget_gib(),
                     (unsigned long long) (kReserveBytes >> 30), kIq3sQ4MaxTokens);
    }
    if (!s.quarantine.empty()) {   // the decode thread is here: no job of an earlier layer is running
        for (uint8_t* p : s.quarantine) s.free_slots.push_back(p);
        s.quarantine.clear();
    }
    ++s.notes;
    Entry& e = s.map[key];
    e.fmt = f;
    e.last_src = src;
    if (e.state == 2 && e.src != src) s.drop(e);   // the blob moved: the repack describes bytes that are no longer this expert's place
    ++e.hits;
    if (e.state == 0 && e.hits >= kHitsToRepack) {
        uint8_t* slot = s.take_slot(iq3s_q4_gu_bytes(f));
        if (slot != nullptr) s.queue_repack(key, e, slot);
    }
    if (++s.since_refresh >= kRefreshEvery) {
        s.since_refresh = 0;
        s.refresh();
    }
}

const uint8_t* iq3s_q4_lookup(uint64_t key, const uint8_t* src) {
    if (!iq3s_q4_enabled()) return nullptr;
    Store& s = store();
    std::lock_guard<std::mutex> lk(s.mu);
    const auto it = s.map.find(key);
    if (it == s.map.end() || it->second.state != 2 || it->second.src != src) return nullptr;
    ++s.hits;
    return it->second.data;
}

void iq3s_q4_invalidate(uint64_t key) noexcept {
    if (!iq3s_q4_enabled()) return;
    Store& s = store();
    std::lock_guard<std::mutex> lk(s.mu);
    const auto it = s.map.find(key);
    if (it == s.map.end()) return;
    if (it->second.state != 0) {
        s.drop(it->second);
        ++s.invalidations;
    }
    it->second.last_src = nullptr;   // not queued again until it is noted at its new place
}

Iq3sQ4Counters iq3s_q4_counters() noexcept {
    Iq3sQ4Counters c;
    if (!iq3s_q4_enabled()) return c;
    Store& s = store();
    for (int t = 0; t <= kIq3sQ4MaxTokens; ++t) c.calls[t] = s.calls[t].load(std::memory_order_relaxed);
    c.blocks = s.blocks.load(std::memory_order_relaxed);
    c.token_blocks = s.token_blocks.load(std::memory_order_relaxed);
    c.ggml_calls = s.ggml_calls.load(std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(s.mu);
    c.notes = s.notes;
    c.hits = s.hits;
    c.repacks = s.repacks;
    c.repack_us = s.repack_us;
    c.invalidations = s.invalidations;
    c.evictions = s.evictions;
    c.refused = s.refused;
    c.slots_total = (uint64_t) s.max_slots;
    c.slots_ready = (uint64_t) s.ready;
    c.slot_bytes = s.slot_bytes;
    return c;
}

int iq3s_q4_line(char* buf, size_t cap, const Iq3sQ4Counters& from) noexcept {
    const Iq3sQ4Counters now = iq3s_q4_counters();
    uint64_t calls = 0;
    for (int t = 1; t <= kIq3sQ4MaxTokens; ++t) calls += now.calls[t] - from.calls[t];
    if (calls == 0 && now.repacks == from.repacks) return 0;
    const uint64_t blocks = now.blocks - from.blocks, tb = now.token_blocks - from.token_blocks;
    const uint64_t lookups_hit = now.hits - from.hits;
    const int n = std::snprintf(buf, cap,
                                "STRATA_CPU_Q4REPACK=%g: this request: %llu range calls on repacked experts (tokens per call 1:%llu 2:%llu 3:%llu 4:%llu; ggml order %llu), %llu blocks, %llu "
                                "token-blocks; %llu jobs found a repack of %llu CPU evaluations noted; %llu repacked (%.1f ms each on average), %llu dropped by swaps, %llu "
                                "traded; slots %llu of %llu ready (%.2f MiB each)",
                                iq3s_q4_budget_gib(), (unsigned long long) calls, (unsigned long long) (now.calls[1] - from.calls[1]),
                                (unsigned long long) (now.calls[2] - from.calls[2]), (unsigned long long) (now.calls[3] - from.calls[3]),
                                (unsigned long long) (now.calls[4] - from.calls[4]), (unsigned long long) (now.ggml_calls - from.ggml_calls),
                                (unsigned long long) blocks, (unsigned long long) tb, (unsigned long long) lookups_hit,
                                (unsigned long long) (now.notes - from.notes), (unsigned long long) (now.repacks - from.repacks),
                                now.repacks > from.repacks ? (double) (now.repack_us - from.repack_us) / 1e3 / (double) (now.repacks - from.repacks) : 0.0,
                                (unsigned long long) (now.invalidations - from.invalidations), (unsigned long long) (now.evictions - from.evictions),
                                (unsigned long long) now.slots_ready, (unsigned long long) now.slots_total, (double) now.slot_bytes / 1048576.0);
    return n;
}

}  // namespace strata::kernels::cpu
