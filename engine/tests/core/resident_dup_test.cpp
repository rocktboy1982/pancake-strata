// resident_dup.hpp (STRATA_RESIDENT_DUP) and resident_commit.hpp (STRATA_RESIDENT_COMMIT_THREADS): the switch parsing, the RAM budget, the
// choice of the duplicated experts, a deterministic host model of the resident RAM copy's ownership table across adaptive swaps (the
// bytes of every expert that has a slot are checked after every swap), and the batched commit against the serial loop.  CPU only.
#include "strata/core/resident_commit.hpp"
#include "strata/core/resident_dup.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <vector>

using namespace strata::core;

static int checks = 0;
static void check(bool ok, const char* what) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

static const uint64_t GiB = 1ull << 30;
static const uint64_t kNo = kResidentDupNoSlot;

// the ownership flip of detail::exchange_cache_complement (expert_source.cpp), as it is
static bool exchange_model(std::vector<uint64_t>& offsets, size_t in, size_t out) {
    if (in == out || in >= offsets.size() || out >= offsets.size() || offsets[in] == kNo || offsets[out] != kNo) return false;
    offsets[out] = offsets[in];
    offsets[in] = kNo;
    return true;
}

// ---- the host model: a RAM copy of L layers x E experts, G of each layer in a GPU cache
namespace {
constexpr int64_t L = 6, E = 32, G = 12;
struct Model {
    std::vector<uint64_t> blob;        // bytes per layer (two sizes, as the IQ3_S layers differ)
    std::vector<uint64_t> offsets;     // RAM slot per expert, kNo = none
    std::vector<uint8_t> gpu;          // 1 = in the GPU cache
    std::vector<uint8_t> ram;          // the copy: every byte of a slot holds the id (mod 251) of the expert that is there
    uint64_t bytes = 0;
    std::vector<uint32_t> rank_pos;    // 0 = hottest
    Model() : blob((size_t) L), offsets((size_t) (L * E), kNo), gpu((size_t) (L * E), 0), rank_pos((size_t) (L * E)) {
        for (int64_t l = 0; l < L; ++l) blob[(size_t) l] = l % 2 ? 40 : 56;
        // the hottest G of a layer sit on the GPU (the cache fills in rank order): expert index = hotness order inside the layer
        uint32_t r = 0;
        for (int64_t e = 0; e < E; ++e)
            for (int64_t l = 0; l < L; ++l) rank_pos[(size_t) (l * E + e)] = r++;
        for (int64_t l = 0; l < L; ++l)
            for (int64_t e = 0; e < G; ++e) gpu[(size_t) (l * E + e)] = 1;
        for (int64_t l = 0; l < L; ++l)
            for (int64_t e = G; e < E; ++e) { offsets[(size_t) (l * E + e)] = bytes; bytes += blob[(size_t) l]; }
        ram.assign((size_t) bytes, 0);
    }
    uint64_t size_of(size_t idx) const { return blob[idx / (size_t) E]; }
    uint8_t mark(size_t idx) const { return (uint8_t) (idx % 251 + 1); }
    void fill() {   // the copy is read from the files: every slot holds its expert
        for (size_t i = 0; i < offsets.size(); ++i)
            if (offsets[i] != kNo) std::memset(ram.data() + offsets[i], mark(i), (size_t) size_of(i));
    }
    // the plan: dup slots appended after the complement
    int64_t plan_dup(uint64_t cap, uint64_t max_count) {
        std::vector<ResidentDupCandidate> c;
        for (size_t i = 0; i < offsets.size(); ++i)
            if (gpu[i] && offsets[i] == kNo) c.push_back({i, rank_pos[i], (int32_t) (i % (size_t) E)});
        uint64_t taken = 0;
        const int64_t n = append_resident_dup(offsets, bytes, E, blob, order_resident_dup(std::move(c)), cap, max_count, taken);
        ram.resize((size_t) bytes, 0);
        return n;
    }
    bool consistent() const {   // slots in range and disjoint; every non-GPU expert has a slot; every slot holds its expert's bytes
        std::vector<uint8_t> used((size_t) bytes, 0);
        for (size_t i = 0; i < offsets.size(); ++i) {
            if (offsets[i] == kNo) { if (!gpu[i]) return false; continue; }
            if (offsets[i] > bytes || size_of(i) > bytes - offsets[i]) return false;
            for (uint64_t b = 0; b < size_of(i); ++b) {
                if (used[(size_t) (offsets[i] + b)]++) return false;
                if (ram[(size_t) (offsets[i] + b)] != mark(i)) return false;
            }
        }
        return true;
    }
    // one adaptive swap: `in` (not on the GPU, in RAM) takes a GPU slot, `out` (on the GPU) leaves it.  Returns whether a copy back ran.
    bool swap(size_t in, size_t out) {
        const bool cb = resident_swap_needs_copy_back(offsets, in, out);
        if (cb) {   // the exchange buffer takes out's GPU bytes, the commit puts them into in's place
            std::memset(ram.data() + offsets[in], mark(out), (size_t) size_of(out));
            exchange_model(offsets, in, out);
        }
        gpu[in] = 1;
        gpu[out] = 0;
        return cb;
    }
};

struct Lcg {
    uint64_t s;
    uint32_t next() { s = s * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t) (s >> 33); }
};

// the same swap stream against a model; returns the copy backs
int64_t run_swaps(Model& m, int rounds, uint64_t seed, int64_t* no_copy_back) {
    Lcg g{seed};
    int64_t cb = 0, nocb = 0;
    for (int r = 0; r < rounds; ++r) {
        const int64_t l = g.next() % L;
        // in: a random expert of the layer that is off the GPU; out: biased to the cold end of the GPU set (the adaptive tier evicts
        // the experts it counts least): one of the last 5 GPU experts by rank 80% of the time, any 20%
        std::vector<size_t> off, on;
        for (int64_t e = 0; e < E; ++e) (m.gpu[(size_t) (l * E + e)] ? on : off).push_back((size_t) (l * E + e));
        if (off.empty() || on.empty()) continue;
        size_t in = off[g.next() % off.size()];
        if (m.offsets[in] == kNo) continue;   // `in` must be held in RAM (resident_stage_swaps)
        std::sort(on.begin(), on.end(), [&](size_t a, size_t b) { return m.rank_pos[a] < m.rank_pos[b]; });
        const size_t out = g.next() % 5 < 4 ? on[on.size() - 1 - g.next() % std::min<size_t>(5, on.size())] : on[g.next() % on.size()];
        if (m.swap(in, out)) ++cb; else ++nocb;
        if (!m.consistent()) { std::fprintf(stderr, "inconsistent after swap round %d\n", r); std::exit(1); }
    }
    if (no_copy_back != nullptr) *no_copy_back = nocb;
    return cb;
}
}  // namespace

int main() {
    // ---- the switch
    check(!parse_resident_dup(nullptr).on, "unset: off");
    check(!parse_resident_dup("").on, "empty: off");
    check(!parse_resident_dup("0").on, "0: off");
    check(!parse_resident_dup("off").on, "off: off");
    check(!parse_resident_dup("-3").on, "negative: off");
    check(!parse_resident_dup("8x").on, "mistyped: off");
    check(!parse_resident_dup("0n").on, "zero count: off");
    check(parse_resident_dup("auto").on && parse_resident_dup("auto").automatic, "auto");
    check(parse_resident_dup("8").on && parse_resident_dup("8").bytes == 8 * GiB && !parse_resident_dup("8").by_count, "8 GiB");
    check(parse_resident_dup("2.5").bytes == GiB * 5 / 2, "2.5 GiB");
    check(parse_resident_dup("3000n").by_count && parse_resident_dup("3000n").count == 3000, "3000 experts");

    // ---- the RAM budget: min(request, spare - reserve); the box: ~13 GiB spare after the copy, 4 GiB reserve
    const ResidentDupSpec a = parse_resident_dup("auto"), g4 = parse_resident_dup("4"), g20 = parse_resident_dup("20"),
                          n = parse_resident_dup("5000n");
    const uint64_t copy = 36 * GiB + GiB * 17 / 20;   // 36.85 GiB
    const uint64_t avail = copy + 13 * GiB;
    check(resident_dup_cap_bytes(a, avail, copy, kResidentDupReserve) == 8 * GiB, "auto on 13 GiB spare: 8 GiB (the cap), 9 GiB would fit");
    check(resident_dup_cap_bytes(g4, avail, copy, kResidentDupReserve) == 4 * GiB, "4 GiB asked, 9 fit: 4");
    check(resident_dup_cap_bytes(g20, avail, copy, kResidentDupReserve) == 9 * GiB, "20 GiB asked: cut to spare - reserve = 9 GiB");
    check(resident_dup_cap_bytes(n, avail, copy, kResidentDupReserve) == 9 * GiB, "a count is bounded by the spare RAM alone");
    check(resident_dup_cap_bytes(a, copy + 3 * GiB, copy, kResidentDupReserve) == 0, "3 GiB spare, 4 reserve: nothing kept");
    check(resident_dup_cap_bytes(a, copy + 4 * GiB, copy, kResidentDupReserve) == 0, "spare == reserve: nothing kept");
    check(resident_dup_cap_bytes(a, copy + 6 * GiB, copy, kResidentDupReserve) == 2 * GiB, "6 GiB spare: 2 GiB");
    check(resident_dup_cap_bytes(a, copy + 13 * GiB, copy, 8 * GiB) == 5 * GiB, "an 8 GiB reserve (Windows headroom): 5 GiB");
    check(resident_dup_cap_bytes(a, copy - 1, copy, kResidentDupReserve) == 0, "copy larger than the available RAM: nothing");
    check(resident_dup_cap_bytes(ResidentDupSpec{}, avail, copy, kResidentDupReserve) == 0, "off: nothing");

    // ---- the order: coldest first, deterministic
    {
        std::vector<ResidentDupCandidate> c = {{10, 5, 3}, {11, 9, 1}, {12, 9, 7}, {13, UINT32_MAX, 0}, {14, 9, 7}};
        const std::vector<size_t> o = order_resident_dup(c);
        check(o.size() == 5 && o[0] == 13, "not in the profile: the coldest");
        check(o[1] == 14 && o[2] == 12, "same rank, same slot: higher index first");
        check(o[3] == 11 && o[4] == 10, "then by rank position");
        check(order_resident_dup(c) == o, "deterministic");
    }

    // ---- the planner
    {
        Model m;
        const uint64_t before = m.bytes;
        const std::vector<uint64_t> off0 = m.offsets;
        check(m.plan_dup(0, UINT64_MAX) == 0 && m.bytes == before && m.offsets == off0, "cap 0: the plan is untouched (today's behaviour)");
        check(m.plan_dup(1000, 0) == 0 && m.bytes == before, "count 0: untouched");
        const int64_t k = m.plan_dup(10 * 56 + 5 * 40, UINT64_MAX);
        check(k > 0 && m.bytes > before && m.bytes - before <= 10 * 56 + 5 * 40, "the budget bounds the growth");
        // the kept ones are the coldest GPU experts: the highest rank positions among the GPU set
        std::set<size_t> kept;
        for (size_t i = 0; i < m.offsets.size(); ++i)
            if (m.gpu[i] && m.offsets[i] != kNo) kept.insert(i);
        check((int64_t) kept.size() == k, "only GPU experts were given a slot");
        m.fill();
        check(m.consistent(), "after the plan: slots disjoint, in range, bytes right");
        // twice: no second slot for an expert that has one
        const uint64_t b2 = m.bytes;
        const int64_t k2 = m.plan_dup(10 * 56 + 5 * 40, UINT64_MAX);
        m.fill();
        check(m.bytes - b2 <= 10 * 56 + 5 * 40 && m.consistent(), "a second pass only adds experts without a slot");
        (void) k2;
        // by count
        Model c;
        check(c.plan_dup(UINT64_MAX / 2, 7) == 7, "a count of 7 keeps 7");
        // an unlimited budget keeps every GPU expert
        Model u;
        check(u.plan_dup(UINT64_MAX / 2, UINT64_MAX) == L * G, "unbounded: every GPU expert");
        u.fill();
        check(u.consistent(), "all duplicated: consistent");
    }

    // ---- the first K kept are exactly the K coldest (a count, same sizes): rank order of the GPU set, reversed
    {
        Model m;
        std::vector<size_t> gpu_by_cold;
        for (size_t i = 0; i < m.gpu.size(); ++i) if (m.gpu[i]) gpu_by_cold.push_back(i);
        std::sort(gpu_by_cold.begin(), gpu_by_cold.end(), [&](size_t a, size_t b) { return m.rank_pos[a] > m.rank_pos[b]; });
        m.plan_dup(UINT64_MAX / 2, 9);
        for (size_t j = 0; j < 9; ++j) check(m.offsets[gpu_by_cold[j]] != kNo, "the 9 coldest GPU experts have a slot");
        check(m.offsets[gpu_by_cold[9]] == kNo, "the 10th does not");
    }

    // ---- the swap model: with and without the duplicates, same stream; bytes valid after every swap (run_swaps checks)
    {
        Model base;
        base.fill();
        int64_t base_nocb = 0;
        const int64_t base_cb = run_swaps(base, 4000, 7, &base_nocb);
        check(base_cb > 3000 && base_nocb == 0, "no duplicates: every swap copies back");
        for (const uint64_t cap : {uint64_t(0), uint64_t(8 * 56 + 8 * 40), uint64_t(L * G * 56)}) {
            Model d;
            d.plan_dup(cap, UINT64_MAX);
            d.fill();
            check(d.consistent(), "model consistent before the swaps");
            int64_t nocb = 0;
            const int64_t cb = run_swaps(d, 4000, 7, &nocb);
            check(cb <= base_cb, "duplicates never add a copy back");
            if (cap == 0) check(cb == base_cb && nocb == 0, "cap 0 behaves as today");
            if (cap == uint64_t(L * G * 56)) check(cb == 0 && nocb > 3000, "everything duplicated: no swap copies back");
            if (cap == uint64_t(8 * 56 + 8 * 40)) check(cb < base_cb && nocb > 0, "a partial budget removes some copy backs");
            std::printf("  dup cap %5llu B: copy backs %lld, without %lld of %lld swaps\n", (unsigned long long) cap, (long long) cb,
                        (long long) nocb, (long long) (cb + nocb));
        }
    }

    // ---- the batched commit: byte-identical to the serial loop for every thread count
    {
        const size_t blob = 1500 * 1000 + 17;   // not a round number: pieces cut inside a copy
        const int copies_n = 9;
        std::vector<uint8_t> src((size_t) copies_n * blob), want((size_t) copies_n * blob + 64, 0xAB), got(want);
        uint32_t x = 12345;
        for (auto& b : src) { x = x * 1664525u + 1013904223u; b = (uint8_t) (x >> 24); }
        std::vector<CommitCopy> copies;
        for (int i = 0; i < copies_n; ++i) copies.push_back({want.data() + (size_t) (copies_n - 1 - i) * blob, src.data() + (size_t) i * blob, blob});
        run_commit_copies(copies, 1);
        for (const int t : {0, 1, 2, 3, 4, 7, 16}) {
            got.assign(got.size(), 0xAB);
            std::vector<CommitCopy> c2;
            for (int i = 0; i < copies_n; ++i) c2.push_back({got.data() + (size_t) (copies_n - 1 - i) * blob, src.data() + (size_t) i * blob, blob});
            run_commit_copies(c2, t);
            check(got == want, "batched commit == serial");
        }
        check(resident_commit_threads(nullptr) == 0 && resident_commit_threads("0") == 0 && resident_commit_threads("x") == 0, "threads: off");
        check(resident_commit_threads("4") == 4 && resident_commit_threads("99") == 16, "threads: n, capped at 16");
        const std::vector<size_t> cut = commit_cuts(100, 3);
        check(cut.size() == 4 && cut[0] == 0 && cut[3] == 100 && cut[1] == 34 && cut[2] == 67, "cuts balanced");
        std::vector<CommitCopy> none;
        run_commit_copies(none, 8);   // nothing to do
    }
    std::printf("resident_dup_test: %d checks passed\n", checks);
    return 0;
}
