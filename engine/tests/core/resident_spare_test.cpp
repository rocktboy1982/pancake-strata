// resident_dup.hpp, STRATA_RESIDENT_SPARE (journal phase 2): the switch, the RAM budget, the slot plan, the free list, and a deterministic host model of
// FileExpertSource's ownership table, override table and spare-slot free list across >= 10,000 random adaptive swaps with DUP + SPARE.  CPU only.
//
// What is modelled (it mirrors expert_source.cpp one to one; the GPU copies are memcpy between the model's "GPU slot" bytes and the RAM arena):
//   stage    resident_stage_swaps: kind = resident_swap_kind(in has slot, out has slot, spare free); Spare: reserve + D2H into the spare slot +
//            stage_spare (override_[out] = the slot); CopyBack: D2H into an exchange buffer + stage_exchange; Drop: nothing.
//   in-flight  the GPU slot of `out` is overwritten by `in` (poisoned here), the CPU reads `out` through override_ and `in` from its own RAM slot.
//   commit   Spare: assign_spare_slot (ownership only); CopyBack: memcpy into in's place + the exchange flip.  override_ cleared.
// Checked after EVERY round: slots (owned + in-flight + free) pairwise disjoint and in range; every owned slot holds exactly its expert's bytes;
// the free slots untouched; clean count = clean0 + spare swaps (monotone, bounded by dup + spare); the reader's view of `out` is the old bytes
// until the commit and the same bytes after; copy backs after the unclean set is exhausted are 0.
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

namespace {
constexpr int64_t L = 6, E = 32, G = 12;
constexpr uint8_t kPoison = 0xEE;

struct Lcg {
    uint64_t s;
    uint32_t next() { s = s * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t) (s >> 33); }
};

struct Model {
    std::vector<uint64_t> blob;
    std::vector<uint64_t> offsets;
    std::vector<uint8_t> gpu;
    std::vector<uint8_t> ram;
    std::vector<uint8_t> xbuf;                      // the exchange buffers (cap x 56)
    std::vector<const uint8_t*> override_;
    struct Staged { size_t in, out; int64_t q; uint64_t bytes; uint64_t spare_at; };
    std::vector<Staged> staged;
    ResidentSparePool pool;
    std::vector<uint32_t> rank_pos;
    uint64_t bytes = 0;
    int64_t dup_kept = 0, spare_total = 0;
    int64_t n_spare = 0, n_cb = 0, n_drop = 0;
    static constexpr int64_t kXcap = 8;

    Model() : blob((size_t) L), offsets((size_t) (L * E), kNo), gpu((size_t) (L * E), 0), xbuf((size_t) (kXcap * 56), kPoison),
              override_((size_t) (L * E), nullptr), rank_pos((size_t) (L * E)) {
        for (int64_t l = 0; l < L; ++l) blob[(size_t) l] = l % 2 ? 40 : 56;
        uint32_t r = 0;
        for (int64_t e = 0; e < E; ++e)
            for (int64_t l = 0; l < L; ++l) rank_pos[(size_t) (l * E + e)] = r++;
        for (int64_t l = 0; l < L; ++l)
            for (int64_t e = 0; e < G; ++e) gpu[(size_t) (l * E + e)] = 1;
        for (int64_t l = 0; l < L; ++l)
            for (int64_t e = G; e < E; ++e) { offsets[(size_t) (l * E + e)] = bytes; bytes += blob[(size_t) l]; }
    }
    uint64_t size_of(size_t i) const { return blob[i / (size_t) E]; }
    static uint8_t mark(size_t i) { return (uint8_t) (i % 251 + 1); }
    int64_t layer_of(size_t i) const { return (int64_t) (i / (size_t) E); }

    // pin_cache_complement: the duplicates, then the spare slots, then the arena
    void plan(uint64_t dup_cap, uint64_t dup_count, uint64_t spare_cap, uint64_t spare_count) {
        std::vector<ResidentDupCandidate> c;
        for (size_t i = 0; i < offsets.size(); ++i)
            if (gpu[i] && offsets[i] == kNo) c.push_back({i, rank_pos[i], (int32_t) (i % (size_t) E)});
        uint64_t taken = 0;
        dup_kept = append_resident_dup(offsets, bytes, E, blob, order_resident_dup(std::move(c)), dup_cap, dup_count, taken);
        uint64_t st = 0;
        const std::vector<ResidentSpareSlot> sp = plan_resident_spare(bytes, blob, spare_cap, spare_count, st);
        for (const auto& s : sp) pool.add(s.bytes, s.offset);
        spare_total = (int64_t) sp.size();
        ram.assign((size_t) bytes, kPoison);   // free spare slots stay poisoned: nothing may ever read or write one while it is free
        for (size_t i = 0; i < offsets.size(); ++i)
            if (offsets[i] != kNo) std::memset(ram.data() + offsets[i], mark(i), (size_t) size_of(i));
    }
    int64_t clean_count() const {
        int64_t n = 0;
        for (size_t i = 0; i < offsets.size(); ++i) n += gpu[i] && offsets[i] != kNo;
        return n;
    }
    int64_t unclean_count() const {
        int64_t n = 0;
        for (size_t i = 0; i < offsets.size(); ++i) n += gpu[i] && offsets[i] == kNo;
        return n;
    }
    // the reader: what a CPU row of expert `i` sees (FileExpertSource::blob: the copy first, then the override); null = the file
    const uint8_t* read(size_t i) const {
        if (offsets[i] != kNo) return ram.data() + offsets[i];
        return override_[i];
    }
    bool bytes_are(const uint8_t* p, size_t i) const {
        if (p == nullptr) return false;
        for (uint64_t b = 0; b < size_of(i); ++b) if (p[b] != mark(i)) return false;
        return true;
    }
    // the invariants
    bool consistent(const char** why) const {
        struct Iv { uint64_t at, len; };
        std::vector<Iv> iv;
        for (size_t i = 0; i < offsets.size(); ++i) {
            if (offsets[i] == kNo) { if (!gpu[i] && override_[i] == nullptr) { *why = "an expert off the GPU has no slot and no override"; return false; } continue; }
            if (offsets[i] > bytes || size_of(i) > bytes - offsets[i]) { *why = "slot out of range"; return false; }
            iv.push_back({offsets[i], size_of(i)});
            if (!bytes_are(ram.data() + offsets[i], i)) { *why = "a slot does not hold its expert's bytes"; return false; }
        }
        for (const Staged& x : staged)   // an in-flight spare slot is reserved: it is neither owned nor free
            if (x.spare_at != kNo) iv.push_back({x.spare_at, x.bytes});
        for (const ResidentSpareSlot& f : pool.free_slots()) {
            iv.push_back({f.offset, f.bytes});
            for (uint64_t b = 0; b < f.bytes; ++b) if (ram[(size_t) (f.offset + b)] != kPoison) { *why = "a free spare slot was written"; return false; }
        }
        std::sort(iv.begin(), iv.end(), [](const Iv& a, const Iv& b) { return a.at < b.at; });
        for (size_t k = 1; k < iv.size(); ++k)
            if (iv[k - 1].at + iv[k - 1].len > iv[k].at) { *why = "two slots overlap (owned, in-flight or free)"; return false; }
        return true;
    }

    // ---- resident_stage_swaps (the copy backs), step 1
    // returns the kind; the swap is skipped (NoIn, or no exchange buffer left) with false in `taken`
    ResidentSwapKind stage(size_t in, size_t out, bool& taken, int64_t& q_next) {
        taken = false;
        const bool in_has = offsets[in] != kNo, out_has = offsets[out] != kNo;
        const bool spare_free = pool.free_count(size_of(out)) > 0;
        const ResidentSwapKind k = resident_swap_kind(in_has, out_has, spare_free);
        switch (k) {
        case ResidentSwapKind::NoIn: return k;
        case ResidentSwapKind::Drop: taken = true; ++n_drop; return k;
        case ResidentSwapKind::Spare: {
            const uint64_t at = pool.reserve(size_of(out));
            check(at != kNo, "reserve succeeds when free_count > 0");
            std::memset(ram.data() + at, mark(out), (size_t) size_of(out));   // the D2H of out's GPU bytes
            check(override_[out] == nullptr, "stage_spare: out not already overridden");
            override_[out] = ram.data() + at;
            staged.push_back({in, out, -1, size_of(out), at});
            taken = true;
            ++n_spare;
            return k;
        }
        case ResidentSwapKind::CopyBack: {
            if (q_next >= kXcap) return k;   // no exchange buffer left: the swap waits for a later round
            std::memset(xbuf.data() + (size_t) q_next * 56, mark(out), (size_t) size_of(out));
            override_[out] = xbuf.data() + (size_t) q_next * 56;
            staged.push_back({in, out, q_next, size_of(out), kNo});
            ++q_next;
            taken = true;
            ++n_cb;
            return k;
        }
        }
        return k;
    }
    // step 2: the GPU copies land: `in` is in out's slot (the model's gpu flags; out's old GPU bytes are gone)
    void land(size_t in, size_t out) { gpu[in] = 1; gpu[out] = 0; }
    // step 3: commit_exchanges / commit_flip
    void commit() {
        for (const Staged& x : staged) {
            if (x.spare_at != kNo) {
                check(assign_spare_slot(offsets, x.out, x.spare_at), "assign_spare_slot");
            } else {
                std::memcpy(ram.data() + offsets[x.in], xbuf.data() + (size_t) x.q * 56, (size_t) x.bytes);   // the commit memcpy
                check(offsets[x.in] != kNo && offsets[x.out] == kNo, "exchange flip preconditions");
                offsets[x.out] = offsets[x.in];
                offsets[x.in] = kNo;
            }
            override_[x.out] = nullptr;
        }
        staged.clear();
        std::fill(xbuf.begin(), xbuf.end(), kPoison);   // the buffers are reused by the next round
    }
};

struct Result { int64_t spare = 0, cb = 0, drop = 0, swaps = 0, cb_after_exhausted = 0, rounds_stale_ptr_checked = 0; int64_t clean_final = 0, unclean_final = 0; };

Result run(uint64_t dup_cap, uint64_t dup_count, uint64_t spare_cap, uint64_t spare_count, int swaps_target, uint64_t seed, bool print) {
    Model m;
    m.plan(dup_cap, dup_count, spare_cap, spare_count);
    const char* why = "";
    check(m.consistent(&why), why);
    const int64_t clean0 = m.clean_count(), unclean0 = m.unclean_count();
    check(clean0 == m.dup_kept, "clean0 = the duplicates");
    Lcg g{seed};
    Result r;
    int64_t clean_prev = clean0, spare_prev = 0;
    while (r.swaps < swaps_target) {
        const int k = 1 + (int) (g.next() % 6);   // a round of up to 6 swaps
        struct P { size_t in, out; };
        std::vector<P> round;
        std::set<size_t> used;
        int64_t q = 0;
        for (int t = 0; t < k; ++t) {
            const int64_t l = g.next() % L;
            std::vector<size_t> off, on;
            for (int64_t e = 0; e < E; ++e) (m.gpu[(size_t) (l * E + e)] ? on : off).push_back((size_t) (l * E + e));
            if (off.empty() || on.empty()) continue;
            const size_t in = off[g.next() % off.size()];
            std::sort(on.begin(), on.end(), [&](size_t a, size_t b) { return m.rank_pos[a] < m.rank_pos[b]; });
            const size_t out = g.next() % 5 < 4 ? on[on.size() - 1 - g.next() % std::min<size_t>(5, on.size())] : on[g.next() % on.size()];
            if (used.count(in) || used.count(out)) continue;
            if (m.offsets[in] == kNo) continue;   // `in` must be held in RAM
            // the async tier's "the table moved since the snapshot": a swap dropped after its slot was reserved gives the slot back
            if (m.pool.free_count(m.size_of(out)) > 0 && m.offsets[out] == kNo && g.next() % 40 == 0) {
                const std::vector<ResidentSpareSlot> before = m.pool.free_slots();
                const uint64_t at = m.pool.reserve(m.size_of(out));
                check(m.pool.free_slots().size() + 1 == before.size(), "a reserved slot leaves the free list");
                m.pool.release(m.size_of(out), at);
                const std::vector<ResidentSpareSlot> after = m.pool.free_slots();
                check(after.size() == before.size(), "cancel gives the slot back");
                continue;
            }
            bool taken = false;
            m.stage(in, out, taken, q);
            if (!taken) continue;
            used.insert(in);
            used.insert(out);
            round.push_back({in, out});
            ++r.swaps;
        }
        // in-flight (the CPU computes both until the swap lands): every staged out reads its old bytes through the override, `in` from RAM
        std::vector<std::pair<size_t, const uint8_t*>> snaps;
        for (const P& p : round) {
            const bool staged_out = m.override_[p.out] != nullptr;
            if (staged_out) {
                check(m.offsets[p.out] == kNo, "in flight: out has no slot yet (the planner still sees it as not held)");
                check(m.bytes_are(m.read(p.out), p.out), "in flight: the CPU reads out's old bytes through the override");
                snaps.push_back({p.out, m.read(p.out)});
            }
            check(m.bytes_are(m.read(p.in), p.in), "in flight: in is read from its own RAM slot");
        }
        // the H2D copies land: out's GPU slot is overwritten (poisoning the model's view of it is the point: the reader must not need it)
        for (const P& p : round) m.land(p.in, p.out);
        for (const P& p : round) {   // after the landing and before the commit the override still serves
            if (m.override_[p.out] != nullptr) check(m.bytes_are(m.read(p.out), p.out), "landed, not committed: still the old bytes");
        }
        m.commit();
        ++r.rounds_stale_ptr_checked;
        for (const auto& sn : snaps) {   // a row that began before the commit: its pointer
            const bool is_spare = sn.second >= m.ram.data() && sn.second < m.ram.data() + m.ram.size();
            if (is_spare) {
                check(sn.second == m.ram.data() + m.offsets[sn.first], "a spare out's slot IS its place after the commit: the pointer a reader holds stays valid");
                check(m.bytes_are(sn.second, sn.first), "the reader's pointer still shows the bytes after the commit");
            }
        }
        check(m.consistent(&why), why);
        // counters and monotonicity
        const int64_t clean = m.clean_count();
        check(clean >= clean_prev, "the clean count never falls");
        check(clean == clean0 + m.n_spare, "clean = duplicates + spare swaps (every other swap leaves the count as it was)");
        check(clean <= m.dup_kept + m.spare_total, "bounded by the duplicates plus the spare slots");
        check(m.n_spare - spare_prev <= (int64_t) round.size(), "at most one spare slot per swap");
        check(m.n_spare <= m.spare_total, "never more spare swaps than spare slots");
        check(m.pool.free_total() == m.spare_total - m.n_spare, "the free list = slots - spare swaps (a slot taken is never given back)");
        check(m.unclean_count() == unclean0 - m.n_spare, "unclean = unclean0 - spare swaps (only a spare swap shrinks it)");
        clean_prev = clean;
        spare_prev = m.n_spare;
    }
    // copy backs after the unclean set is empty must be 0: replay the end state with more swaps
    if (m.unclean_count() == 0) {
        const int64_t cb0 = m.n_cb;
        Lcg g2{seed ^ 0x9e3779b97f4a7c15ull};
        for (int t = 0; t < 2000; ++t) {
            const int64_t l = g2.next() % L;
            std::vector<size_t> off, on;
            for (int64_t e = 0; e < E; ++e) (m.gpu[(size_t) (l * E + e)] ? on : off).push_back((size_t) (l * E + e));
            const size_t in = off[g2.next() % off.size()], out = on[g2.next() % on.size()];
            if (m.offsets[in] == kNo) continue;
            bool taken = false;
            int64_t q = 0;
            m.stage(in, out, taken, q);
            m.land(in, out);
            m.commit();
            check(m.consistent(&why), why);
        }
        r.cb_after_exhausted = m.n_cb - cb0;
        check(r.cb_after_exhausted == 0, "no unclean GPU expert left: no swap copies back (swaps are one H2D only)");
        check(m.unclean_count() == 0, "the unclean set stays empty");
    }
    r.spare = m.n_spare; r.cb = m.n_cb; r.drop = m.n_drop;
    r.clean_final = m.clean_count(); r.unclean_final = m.unclean_count();
    if (print)
        std::printf("  dup %2lld spare %3lld/%3lld: %lld swaps = %lld spare + %lld copied back + %lld drops; clean %lld -> %lld, unclean %lld -> %lld, free %lld\n",
                    (long long) m.dup_kept, (long long) m.n_spare, (long long) m.spare_total, (long long) r.swaps, (long long) r.spare,
                    (long long) r.cb, (long long) r.drop, (long long) clean0, (long long) r.clean_final, (long long) unclean0,
                    (long long) r.unclean_final, (long long) m.pool.free_total());
    return r;
}
}  // namespace

int main() {
    // ---- the switch (the DUP grammar) and the RAM budget: the box has 63.6 GB, a 36.85 GiB copy, ~13 GiB spare, 4 GiB reserve
    check(!parse_resident_spare(nullptr).on && !parse_resident_spare("").on && !parse_resident_spare("0").on && !parse_resident_spare("off").on &&
          !parse_resident_spare("4x").on, "spare: unset, empty, 0, off, mistyped: off");
    check(parse_resident_spare("auto").on && parse_resident_spare("auto").automatic, "spare: auto");
    check(parse_resident_spare("6").bytes == 6 * GiB, "spare: 6 GiB");
    check(parse_resident_spare("500n").by_count && parse_resident_spare("500n").count == 500, "spare: a count");
    const uint64_t copy = 36 * GiB + GiB * 17 / 20, avail = copy + 13 * GiB;
    const ResidentDupSpec a = parse_resident_spare("auto");
    check(resident_spare_cap_bytes(a, avail, copy, kResidentDupReserve) == 9 * GiB, "spare auto alone: all 9 GiB of room (13 - 4)");
    check(resident_spare_cap_bytes(a, avail, copy + 8 * GiB, kResidentDupReserve) == 1 * GiB, "after dup auto (8 GiB): 1 GiB of room");
    check(resident_spare_cap_bytes(parse_resident_spare("20"), avail, copy + 4 * GiB, kResidentDupReserve) == 5 * GiB, "after dup 4: 5 GiB of room");
    check(resident_spare_cap_bytes(parse_resident_spare("20"), avail, copy, kResidentDupReserve) == 9 * GiB, "20 asked: cut to the room");
    check(resident_spare_cap_bytes(a, copy + 4 * GiB, copy, kResidentDupReserve) == 0, "spare == reserve: nothing");
    check(resident_spare_cap_bytes(a, copy - 1, copy, kResidentDupReserve) == 0, "copy larger than RAM: nothing");
    check(resident_spare_cap_bytes(a, copy + 100 * GiB, copy, kResidentDupReserve) == kResidentSpareAutoCap, "auto is capped at 12 GiB");
    check(resident_spare_cap_bytes(ResidentDupSpec{}, avail, copy, kResidentDupReserve) == 0, "off: nothing");

    // ---- the slot plan: round-robin over the layers, sizes by layer, bounded
    {
        const std::vector<uint64_t> blob = {56, 40, 56, 40, 56, 40};
        uint64_t bytes = 1000, taken = 0;
        auto s = plan_resident_spare(bytes, blob, 0, UINT64_MAX, taken);
        check(s.empty() && bytes == 1000 && taken == 0, "cap 0: untouched");
        s = plan_resident_spare(bytes, blob, 1000, 0, taken);
        check(s.empty() && bytes == 1000, "count 0: untouched");
        s = plan_resident_spare(bytes, blob, 100000, 12, taken);
        check(s.size() == 12 && bytes == 1000 + taken, "a count of 12");
        uint64_t n56 = 0, n40 = 0, at = 1000;
        for (const auto& x : s) { (x.bytes == 56 ? n56 : n40)++; check(x.offset == at, "contiguous, in order"); at += x.bytes; }
        check(n56 == 6 && n40 == 6, "two sizes share the slots in proportion to their layers");
        bytes = 0;
        s = plan_resident_spare(bytes, blob, 300, UINT64_MAX, taken);
        check(taken <= 300 && taken + 40 > 300 && bytes == taken, "the budget bounds the growth and is used up (a smaller slot may still fit)");
        bytes = 0;
        s = plan_resident_spare(bytes, {0, 0, 56}, 1000, 3, taken);
        check(s.size() == 3 && taken == 168, "layers without a blob are skipped");
    }

    // ---- the free list and the decision
    {
        ResidentSparePool p;
        check(p.reserve(56) == kNo && p.free_total() == 0, "empty pool: nothing to reserve");
        p.add(56, 100); p.add(56, 200); p.add(40, 300);
        check(p.total() == 3 && p.total_bytes() == 152 && p.free_count(56) == 2 && p.free_count(40) == 1 && p.free_count(48) == 0, "counts");
        const uint64_t x = p.reserve(56);
        check((x == 100 || x == 200) && p.free_count(56) == 1, "reserve takes one of the size");
        check(p.reserve(48) == kNo, "no slot of another size");
        p.release(56, x);
        check(p.free_count(56) == 2 && p.free_total() == 3, "release gives it back");
        check(p.reserve(40) == 300 && p.reserve(40) == kNo, "a slot is handed out once");
        p.clear();
        check(p.total() == 0 && p.free_total() == 0, "clear");
        check(resident_swap_kind(false, false, true) == ResidentSwapKind::NoIn && resident_swap_kind(false, true, false) == ResidentSwapKind::NoIn, "no slot for in: plain refill");
        check(resident_swap_kind(true, true, true) == ResidentSwapKind::Drop && resident_swap_kind(true, true, false) == ResidentSwapKind::Drop, "clean victim: drop");
        check(resident_swap_kind(true, false, true) == ResidentSwapKind::Spare, "unclean victim, spare free: spare");
        check(resident_swap_kind(true, false, false) == ResidentSwapKind::CopyBack, "unclean victim, no spare: copy back");
        std::vector<uint64_t> off = {5, kNo, 9};
        check(!assign_spare_slot(off, 0, 50) && off[0] == 5, "out already has a slot: refused, unchanged");
        check(!assign_spare_slot(off, 1, kNo) && off[1] == kNo, "not a slot: refused");
        check(!assign_spare_slot(off, 7, 50), "out of range: refused");
        check(assign_spare_slot(off, 1, 50) && off[1] == 50 && off[0] == 5 && off[2] == 9, "the commit: ownership only");
    }

    // ---- the in-flight override, one swap in detail: out's old bytes until the commit, the same bytes (same address) after
    {
        Model m;
        m.plan(0, 0, 1000, 5);
        const char* why = "";
        check(m.consistent(&why) && m.spare_total == 5, "plan 5 spare slots");
        const size_t in = (size_t) (0 * E + 20), out = (size_t) (0 * E + 3);   // layer 0: in off the GPU with a slot, out on the GPU without
        check(m.offsets[in] != kNo && m.offsets[out] == kNo && m.gpu[out], "setup");
        bool taken = false;
        int64_t q = 0;
        check(m.stage(in, out, taken, q) == ResidentSwapKind::Spare && taken, "an unclean victim with a spare slot takes it");
        const uint8_t* p = m.read(out);
        check(m.bytes_are(p, out), "the reader sees out's bytes through the override");
        m.land(in, out);   // H2D lands: the GPU slot is not out's any more
        check(m.bytes_are(m.read(out), out), "after the landing, before the commit: still the old bytes");
        check(m.offsets[out] == kNo, "out has no slot until the commit");
        m.commit();
        check(m.offsets[out] != kNo && m.read(out) == p && m.bytes_are(p, out), "after the commit: the same address, the same bytes");
        check(m.offsets[in] != kNo && m.gpu[in] && m.bytes_are(m.read(in), in), "in kept its own slot: it is clean");
        check(m.consistent(&why), why);
        // the failure path: a reserved slot that is never staged is free again and untouched
        const std::vector<ResidentSpareSlot> before = m.pool.free_slots();
        const uint64_t at = m.pool.reserve(56);
        check(at != kNo, "reserve");
        m.pool.release(56, at);
        check(m.pool.free_slots().size() == before.size() && m.consistent(&why), "rollback: the slot is free again, bytes untouched");
    }

    // ---- >= 10,000 random swaps with DUP + SPARE (several budgets, several seeds); every round checked inside run()
    int64_t total_swaps = 0;
    {
        const uint64_t big = 1ull << 40;
        struct Cfg { uint64_t dup_cap, dup_count, spare_cap, spare_count; };
        const Cfg cfgs[] = {
            {0, 0, 0, 0},                                  // neither: today
            {0, 0, big, 5},                                // a few spare slots: saturates at once
            {0, 0, big, 24},                               // partial
            {0, 0, big, 60},                               // more than the unclean set (72 - 0): partial
            {0, 0, big, 1000},                             // more than enough: the unclean set empties
            {big, 20, 0, 0},                               // dup only (the earlier phase)
            {big, 20, big, 30},                            // dup + spare
            {big, 40, big, 1000},                          // dup + spare, the unclean set empties
            {big, 72, big, 10},                            // everything duplicated already: spare never used
        };
        for (const Cfg& c : cfgs)
            for (const uint64_t seed : {1ull, 7ull, 12345ull}) {
                const Result r = run(c.dup_cap, c.dup_count, c.spare_cap, c.spare_count, 4000, seed, seed == 7);
                total_swaps += r.swaps;
                if (c.spare_cap == 0) check(r.spare == 0, "no spare slots: no spare swap");
                if (c.spare_cap != 0 && c.spare_count == 5) check(r.spare == 5, "5 spare slots all used");
                if (c.spare_count == 1000) check(r.unclean_final == 0, "enough spare slots: the unclean set empties");
                if (c.dup_count == 72) check(r.spare == 0 && r.cb == 0, "all duplicated: no spare swap, no copy back");
            }
    }
    check(total_swaps >= 10000, ">= 10,000 random swaps run");
    std::printf("resident_spare_test: %d checks passed, %lld swaps\n", checks, (long long) total_swaps);
    return 0;
}
