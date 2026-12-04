// resident_clean.hpp, STRATA_RESIDENT_CLEAN (the write-behind cleaner): the switches, the allowance rule, the candidate choice, and a deterministic host
// model of FileExpertSource's ownership table, override table and spare-slot pool across >= 10,000 rounds of random tier swaps AND cleans.  CPU only.
//
// The model mirrors expert_source.cpp one to one (the GPU copies are memcpy between the model's "GPU slot" bytes and the RAM arena):
//   window   clean_step: finalise the copies in flight (assign each slot, or cancel it), then, if the window carries no tier round and none is in flight,
//            allowance = resident_clean_allowance(...); pick_clean_candidates over the experts the GPU holds without a RAM slot (not just admitted); per
//            pick: spare_reserve, D2H (memset of the model's bytes), the slot is RESERVED (in flight: neither owned nor free); the next window start:
//            clean_assign (assign_spare_slot, ownership only, no in/out swap) or spare_cancel (a copy that was dropped).
//   round    resident_stage_swaps (as in resident_spare_test): Drop / Spare / CopyBack by resident_swap_kind; stage, land, commit; the experts the round
//            admitted are protected from the next window's cleans.  A tier round NEVER starts while a clean is in flight (finalised first).
// Checked after EVERY round: slots (owned + in-flight (spare swaps and cleans) + free) pairwise disjoint and in range; every owned slot holds exactly its
// expert's bytes; free slots untouched (poison); clean count = clean0 + spare swaps + cleans (monotone, bounded by dup + spare slots); cleans <= the budget;
// free = slots - spare swaps - cleans - reserved-in-flight; a cleaned victim's eviction is a Drop (no copy back); a clean never overlaps a staged swap.
#include "strata/core/resident_clean.hpp"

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
    std::vector<uint8_t> gpu, ram, xbuf, cleaned;
    std::vector<const uint8_t*> override_;
    struct Staged { size_t in, out; int64_t q; uint64_t bytes; uint64_t spare_at; };
    std::vector<Staged> staged;
    struct Flight { size_t idx; uint64_t at; uint64_t bytes; };   // a clean D2H issued, not yet assigned
    std::vector<Flight> flight;
    std::vector<uint8_t> protect;
    std::vector<float> usage;
    ResidentSparePool pool;
    std::vector<uint32_t> rank_pos;
    uint64_t bytes = 0;
    int64_t spare_total = 0, n_spare = 0, n_cb = 0, n_drop = 0, n_clean = 0, n_cancel = 0, n_drop_cleaned = 0, n_skipped = 0, n_started = 0, n_cancel_evicted = 0;
    bool overlap = false;   // STRATA_RESIDENT_CLEAN_OVERLAP: a clean may be in flight while a tier round stages and commits swaps
    static constexpr int64_t kXcap = 8;

    Model() : blob((size_t) L), offsets((size_t) (L * E), kNo), gpu((size_t) (L * E), 0), xbuf((size_t) (kXcap * 56), kPoison),
              cleaned((size_t) (L * E), 0), override_((size_t) (L * E), nullptr), protect((size_t) (L * E), 0), usage((size_t) (L * E), 0.0f),
              rank_pos((size_t) (L * E)) {
        for (int64_t l = 0; l < L; ++l) blob[(size_t) l] = l % 2 ? 40 : 56;
        uint32_t r = 0;
        for (int64_t e = 0; e < E; ++e)
            for (int64_t l = 0; l < L; ++l) rank_pos[(size_t) (l * E + e)] = r++;
        for (int64_t l = 0; l < L; ++l)
            for (int64_t e = 0; e < G; ++e) gpu[(size_t) (l * E + e)] = 1;
        for (int64_t l = 0; l < L; ++l)
            for (int64_t e = G; e < E; ++e) { offsets[(size_t) (l * E + e)] = bytes; bytes += blob[(size_t) l]; }
        for (size_t i = 0; i < usage.size(); ++i) usage[i] = (float) (L * E - (int64_t) rank_pos[i]) / (float) (L * E);   // hot = low rank position
    }
    uint64_t size_of(size_t i) const { return blob[i / (size_t) E]; }
    static uint8_t mark(size_t i) { return (uint8_t) (i % 251 + 1); }
    int64_t layer_of(size_t i) const { return (int64_t) (i / (size_t) E); }

    void plan(uint64_t spare_count) {
        uint64_t st = 0;
        const std::vector<ResidentSpareSlot> sp = plan_resident_spare(bytes, blob, UINT64_MAX >> 1, spare_count, st);
        for (const auto& s : sp) pool.add(s.bytes, s.offset);
        spare_total = (int64_t) sp.size();
        ram.assign((size_t) bytes, kPoison);
        for (size_t i = 0; i < offsets.size(); ++i)
            if (offsets[i] != kNo) std::memset(ram.data() + offsets[i], mark(i), (size_t) size_of(i));
    }
    int64_t clean_count() const { int64_t n = 0; for (size_t i = 0; i < offsets.size(); ++i) n += gpu[i] && offsets[i] != kNo; return n; }
    int64_t unclean_count() const { int64_t n = 0; for (size_t i = 0; i < offsets.size(); ++i) n += gpu[i] && offsets[i] == kNo; return n; }
    const uint8_t* read(size_t i) const { return offsets[i] != kNo ? ram.data() + offsets[i] : override_[i]; }
    bool bytes_are(const uint8_t* p, size_t i) const {
        if (p == nullptr) return false;
        for (uint64_t b = 0; b < size_of(i); ++b) if (p[b] != mark(i)) return false;
        return true;
    }
    bool consistent(const char** why) const {
        struct Iv { uint64_t at, len; };
        std::vector<Iv> iv;
        for (size_t i = 0; i < offsets.size(); ++i) {
            if (offsets[i] == kNo) { if (!gpu[i] && override_[i] == nullptr) { *why = "an expert off the GPU has no slot and no override"; return false; } continue; }
            if (offsets[i] > bytes || size_of(i) > bytes - offsets[i]) { *why = "slot out of range"; return false; }
            iv.push_back({offsets[i], size_of(i)});
            if (!bytes_are(ram.data() + offsets[i], i)) { *why = "a slot does not hold its expert's bytes"; return false; }
        }
        for (const Staged& x : staged) if (x.spare_at != kNo) iv.push_back({x.spare_at, x.bytes});
        for (const Flight& f : flight) iv.push_back({f.at, f.bytes});   // a reserved clean slot: neither owned nor free
        for (const ResidentSpareSlot& f : pool.free_slots()) {
            iv.push_back({f.offset, f.bytes});
            for (uint64_t b = 0; b < f.bytes; ++b) if (ram[(size_t) (f.offset + b)] != kPoison) { *why = "a free spare slot was written"; return false; }
        }
        std::sort(iv.begin(), iv.end(), [](const Iv& a, const Iv& b) { return a.at < b.at; });
        for (size_t k = 1; k < iv.size(); ++k)
            if (iv[k - 1].at + iv[k - 1].len > iv[k].at) { *why = "two slots overlap (owned, in-flight or free)"; return false; }
        return true;
    }

    // ---- the swap round (resident_stage_swaps, then the landing, then the commit): same as resident_spare_test
    ResidentSwapKind stage(size_t in, size_t out, bool& taken, int64_t& q_next) {
        taken = false;
        check(overlap || flight.empty(), "a tier swap is staged only after the cleans in flight are finalised (never a clean D2H beside a swap burst) unless STRATA_RESIDENT_CLEAN_OVERLAP");
        const bool in_has = offsets[in] != kNo, out_has = offsets[out] != kNo;
        const ResidentSwapKind k = resident_swap_kind(in_has, out_has, pool.free_count(size_of(out)) > 0);
        switch (k) {
        case ResidentSwapKind::NoIn: return k;
        case ResidentSwapKind::Drop:
            taken = true;
            ++n_drop;
            if (cleaned[out]) { cleaned[out] = 0; ++n_drop_cleaned; }   // FileExpertSource::note_clean_drop
            return k;
        case ResidentSwapKind::Spare: {
            const uint64_t at = pool.reserve(size_of(out));
            check(at != kNo, "reserve succeeds when free_count > 0");
            std::memset(ram.data() + at, mark(out), (size_t) size_of(out));
            check(override_[out] == nullptr, "stage_spare: out not already overridden");
            override_[out] = ram.data() + at;
            staged.push_back({in, out, -1, size_of(out), at});
            taken = true;
            ++n_spare;
            return k;
        }
        case ResidentSwapKind::CopyBack: {
            if (q_next >= kXcap) return k;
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
    void land(size_t in, size_t out) { gpu[in] = 1; gpu[out] = 0; }
    void commit() {
        for (const Staged& x : staged) {
            if (x.spare_at != kNo) {
                check(assign_spare_slot(offsets, x.out, x.spare_at), "assign_spare_slot");
            } else {
                std::memcpy(ram.data() + offsets[x.in], xbuf.data() + (size_t) x.q * 56, (size_t) x.bytes);
                check(offsets[x.in] != kNo && offsets[x.out] == kNo, "exchange flip preconditions");
                offsets[x.out] = offsets[x.in];
                offsets[x.in] = kNo;
            }
            override_[x.out] = nullptr;
        }
        staged.clear();
        std::fill(xbuf.begin(), xbuf.end(), kPoison);
    }

    // ---- the cleaner (FileExpertSource::clean_assign / generate.cpp clean_finalize, clean_step)
    // `cancel_every`: 1 in N finalisations loses its copy (a failed D2H / the tier started): the slot goes back
    void finalize(Lcg& g, uint32_t cancel_every) {
        for (const Flight& f : flight) {
            const bool drop = cancel_every > 0 && g.next() % cancel_every == 0;
            if (!drop && staged.empty() && offsets[f.idx] == kNo && override_[f.idx] == nullptr && assign_spare_slot(offsets, f.idx, f.at)) {
                cleaned[f.idx] = 1;
                ++n_clean;
            } else {
                if (!drop && offsets[f.idx] != kNo) ++n_cancel_evicted;   // the round evicted it meanwhile (it has a slot of its own now): the copy is not needed
                pool.release(f.bytes, f.at);   // spare_cancel: never published; the bytes the aborted copy wrote are overwritten before the slot is owned
                std::memset(ram.data() + f.at, kPoison, (size_t) f.bytes);   // (the model keeps free slots poisoned so the "never read while free" check stays strict)
                ++n_cancel;
            }
        }
        flight.clear();
    }
    void window(const ResidentCleanSpec& spec, int64_t budget, bool tier_round_now, Lcg& g, uint32_t cancel_every) {
        finalize(g, cancel_every);
        const int64_t left = std::min<int64_t>(budget - n_clean, pool.free_total());
        if (left <= 0) return;
        const int k = resident_clean_allowance(spec, tier_round_now, !staged.empty(), !flight.empty(), left);
        if (k <= 0) { ++n_skipped; return; }
        const auto eligible = [&](size_t i) { return gpu[i] && offsets[i] == kNo && !protect[i] && override_[i] == nullptr; };
        const std::vector<ResidentCleanCand> c = pick_clean_candidates(usage, eligible, (size_t) k);
        for (const ResidentCleanCand& x : c) {
            check(eligible(x.index), "a candidate is eligible");
            const uint64_t at = pool.reserve(size_of(x.index));
            if (at == kNo) break;
            std::memset(ram.data() + at, mark(x.index), (size_t) size_of(x.index));   // the D2H of its GPU bytes
            flight.push_back({x.index, at, size_of(x.index)});
            ++n_started;
        }
    }
};

struct Out { int64_t cancel_evicted = 0, cleans = 0, drops_cleaned = 0, cb = 0, spare = 0, drops = 0, swaps = 0, cancels = 0, skipped = 0, rounds = 0, clean_final = 0; };

Out run(uint64_t spare_count, int64_t budget, int per_window, int rounds_target, uint64_t seed, bool cleaner_on, bool print, bool overlap = false) {
    Model m;
    m.overlap = overlap;
    m.plan(spare_count);
    const char* why = "";
    check(m.consistent(&why), why);
    ResidentCleanSpec spec;
    spec.on = cleaner_on;
    spec.per_window = per_window;
    spec.overlap = overlap;
    const int64_t clean0 = m.clean_count(), unclean0 = m.unclean_count();
    Lcg g{seed}, gc{seed ^ 0x5bd1e995u};
    Out r;
    int64_t clean_prev = clean0, n_clean_prev = 0;
    for (int round = 0; round < rounds_target; ++round) {
        const bool tier_round = g.next() % 4 == 0;   // a window with a tier round after it
        if (cleaner_on) m.window(spec, budget, tier_round, gc, 25);
        if (tier_round) {
            if (cleaner_on && !overlap) m.finalize(gc, 25);   // the window start finalises before the tier posts (a no-op when the window step already did)
            check(overlap || m.flight.empty(), "no clean in flight when the tier round starts (unless it overlaps: then its job waits for the event)");
            const int k = 1 + (int) (g.next() % 6);
            struct P { size_t in, out; };
            std::vector<P> rd;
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
                if (m.offsets[in] == kNo) continue;
                bool taken = false;
                m.stage(in, out, taken, q);
                if (!taken) continue;
                used.insert(in);
                used.insert(out);
                rd.push_back({in, out});
                ++r.swaps;
            }
            std::vector<std::pair<size_t, const uint8_t*>> snaps;
            for (const P& p : rd) {
                if (m.override_[p.out] != nullptr) {
                    check(m.offsets[p.out] == kNo, "in flight: out has no slot yet");
                    check(m.bytes_are(m.read(p.out), p.out), "in flight: the CPU reads out's old bytes through the override");
                    snaps.push_back({p.out, m.read(p.out)});
                }
                check(m.bytes_are(m.read(p.in), p.in), "in flight: in is read from its own RAM slot");
            }
            for (const P& p : rd) m.land(p.in, p.out);
            m.commit();
            std::fill(m.protect.begin(), m.protect.end(), 0);   // generate.cpp adapt(): the experts this round admitted
            for (const P& p : rd) m.protect[p.in] = 1;
            for (const auto& sn : snaps) {
                const bool is_spare = sn.second >= m.ram.data() && sn.second < m.ram.data() + m.ram.size();
                if (is_spare) check(sn.second == m.ram.data() + m.offsets[sn.first], "a spare out's slot IS its place after the commit");
            }
        }
        check(m.consistent(&why), why);
        const int64_t clean = m.clean_count();
        check(clean >= clean_prev, "the clean count never falls");
        check(m.n_clean >= n_clean_prev, "the clean counter is monotone");
        check(m.n_clean <= budget || !cleaner_on, "cleans never exceed the budget");
        check(m.n_clean + m.n_spare <= m.spare_total, "cleans + spare swaps never exceed the pool");
        check(clean == clean0 + m.n_spare + m.n_clean, "clean = start + spare swaps + cleans (a drop or a copy back leaves the count as it was)");
        check(m.pool.free_total() == m.spare_total - m.n_spare - m.n_clean - (int64_t) m.flight.size(), "free = slots - spare swaps - cleans - reserved in flight");
        check(m.unclean_count() == unclean0 - m.n_spare - m.n_clean, "unclean = start - spare swaps - cleans");
        check((int) m.flight.size() <= per_window, "at most K copies in flight");
        clean_prev = clean;
        n_clean_prev = m.n_clean;
        ++r.rounds;
    }
    m.finalize(gc, 0);
    check(m.consistent(&why), why);
    r.cleans = m.n_clean; r.drops_cleaned = m.n_drop_cleaned; r.cb = m.n_cb; r.spare = m.n_spare; r.drops = m.n_drop; r.cancels = m.n_cancel;
    r.skipped = m.n_skipped; r.cancel_evicted = m.n_cancel_evicted; r.clean_final = m.clean_count();
    if (print)
        std::printf("  pool %3lld budget %3lld K %2d %s: %d rounds, %lld swaps = %lld spare + %lld copied back + %lld drops (%lld of cleaned victims); %lld cleans, %lld cancelled, %lld skipped; clean %lld -> %lld\n",
                    (long long) m.spare_total, (long long) budget, per_window, cleaner_on ? "clean" : "plain", rounds_target, (long long) r.swaps, (long long) r.spare,
                    (long long) r.cb, (long long) r.drops, (long long) r.drops_cleaned, (long long) r.cleans, (long long) r.cancels, (long long) r.skipped,
                    (long long) clean0, (long long) r.clean_final);
    return r;
}
}  // namespace

int main() {
    // ---- the switch
    check(!parse_resident_clean(nullptr).on && !parse_resident_clean("").on && !parse_resident_clean("0").on && !parse_resident_clean("off").on &&
          !parse_resident_clean("-3").on && !parse_resident_clean("2.5").on && !parse_resident_clean("4x").on, "clean: unset, empty, 0, off, negative, fractional, mistyped: off");
    check(parse_resident_clean("auto").on && parse_resident_clean("auto").automatic && parse_resident_clean("auto").per_window == kResidentCleanAuto, "clean: auto = 4");
    check(parse_resident_clean("1").on && parse_resident_clean("1").per_window == 1 && !parse_resident_clean("1").automatic, "clean: 1");
    check(parse_resident_clean("8").per_window == 8, "clean: 8");
    check(parse_resident_clean("100000").per_window == kResidentCleanMaxPerWindow, "clean: cut to the maximum");
    check(parse_resident_clean_slots(nullptr) == kResidentCleanDefaultSlots && parse_resident_clean_slots("") == kResidentCleanDefaultSlots &&
          parse_resident_clean_slots("0") == kResidentCleanDefaultSlots && parse_resident_clean_slots("-5") == kResidentCleanDefaultSlots &&
          parse_resident_clean_slots("abc") == kResidentCleanDefaultSlots && kResidentCleanDefaultSlots == 1500, "slots: default 1500 for unset / mistyped");
    check(parse_resident_clean_slots("2000") == 2000 && parse_resident_clean_slots("7") == 7, "slots: a whole number");
    check(parse_resident_clean_slots("99999999999") == kResidentCleanMaxSlots, "slots: cut to the maximum");

    // ---- the spare spec the copy plans with
    {
        const ResidentCleanSpec off, on = parse_resident_clean("4");
        check(!resident_spare_spec_with_clean(nullptr, off, 1500).on, "no spare, no clean: no pool");
        check(!resident_spare_spec_with_clean("", off, 1500).on, "empty spare, no clean: no pool");
        const ResidentDupSpec own = resident_spare_spec_with_clean(nullptr, on, 1500);
        check(own.on && own.by_count && own.count == 1500 && !own.automatic, "clean alone: its own pool of the budget's slots (a count)");
        const ResidentDupSpec both = resident_spare_spec_with_clean("auto", on, 1500);
        check(both.on && both.automatic && !both.by_count, "spare on: the spare's spec (the cleaner takes from the same pool)");
        check(resident_spare_spec_with_clean("6", off, 1500).bytes == 6 * (1ull << 30), "spare alone: unchanged");
        // the RAM math on the box: 63.6 GB, 36.85 GiB copy, 4 GiB reserve: 1500 slots of 2.05 MB = 2.86 GiB fit in the 9 GiB of room; 6000 slots (11.4 GiB) are cut to the room
        const uint64_t GiB = 1ull << 30, copy = 36 * GiB + GiB * 17 / 20, avail = copy + 13 * GiB;
        const uint64_t cap1500 = resident_spare_cap_bytes(own, avail, copy, kResidentDupReserve);
        check(cap1500 == 9 * GiB, "room for the by-count pool is 9 GiB (13 spare - 4 reserve)");
        std::vector<uint64_t> blob(40, 2050000);
        uint64_t bytes = copy, taken = 0;
        auto plan = plan_resident_spare(bytes, blob, cap1500, own.count, taken);
        check(plan.size() == 1500 && taken == 1500ull * 2050000ull && taken < 3 * GiB, "1500 slots at 2.05 MB = 2.86 GiB");
        const ResidentCleanSpec big = parse_resident_clean("4");
        const ResidentDupSpec big_own = resident_spare_spec_with_clean(nullptr, big, 6000);
        taken = 0; bytes = copy;
        plan = plan_resident_spare(bytes, blob, resident_spare_cap_bytes(big_own, avail, copy, kResidentDupReserve), big_own.count, taken);
        check(plan.size() == 4713 && taken <= 9 * GiB, "6000 asked: cut to the 9 GiB of room (4713 slots)");
        check(avail - bytes >= 4 * GiB, "at least the 4 GiB reserve stays free");
        check(resident_spare_cap_bytes(own, copy + 3 * GiB, copy, kResidentDupReserve) == 0, "3 GiB spare is under the reserve: no pool, the cleaner has no budget");
    }

    // ---- the allowance rule
    {
        const ResidentCleanSpec s = parse_resident_clean("4");
        check(resident_clean_allowance(s, false, false, false, 100) == 4, "idle window: K");
        check(resident_clean_allowance(s, false, false, false, 3) == 3, "cut to the slots left");
        check(resident_clean_allowance(s, false, false, false, 0) == 0, "no slots left: none");
        check(resident_clean_allowance(s, true, false, false, 100) == 0, "a tier round this window: none (never beside a swap burst)");
        check(resident_clean_allowance(s, false, true, false, 100) == 0, "a tier round in flight / staged: none");
        check(resident_clean_allowance(s, false, false, true, 100) == 0, "a clean in flight: none (finalised first)");
        check(resident_clean_allowance(ResidentCleanSpec{}, false, false, false, 100) == 0, "off: none");
        ResidentCleanSpec ov = s;
        ov.overlap = true;
        check(resident_clean_allowance(ov, true, false, false, 100) == 4, "overlap: a window with a tier round may clean (its round waits for the event)");
        check(resident_clean_allowance(ov, true, true, false, 100) == 0 && resident_clean_allowance(ov, false, false, true, 100) == 0, "overlap: a staged / in-flight round or a clean in flight still blocks");
        check(!parse_resident_clean("4").overlap && !parse_resident_clean("auto").overlap, "the overlap is never part of the K switch");
        check(!parse_resident_clean_overlap(nullptr) && !parse_resident_clean_overlap("") && !parse_resident_clean_overlap("0") && !parse_resident_clean_overlap("off") &&
              !parse_resident_clean_overlap("2"), "overlap: unset, empty, 0, off, mistyped: off");
        check(parse_resident_clean_overlap("1") && parse_resident_clean_overlap("on") && parse_resident_clean_overlap("true") && parse_resident_clean_overlap("yes"), "overlap: 1 / on / true / yes");
    }

    // ---- the candidate choice
    {
        std::vector<float> u = {5, 1, 3, 0, 0, 2, 9, 0};
        auto elig = [&](size_t i) { return i != 5; };
        auto c = pick_clean_candidates(u, elig, 3);
        check(c.size() == 3 && c[0].index == 7 && c[1].index == 4 && c[2].index == 3, "the 3 coldest (ties: the higher index first); index 5 skipped");
        c = pick_clean_candidates(u, elig, 100);
        check(c.size() == 7 && c.back().index == 6, "k larger than the eligible set: all of them, hottest last");
        for (size_t i = 1; i < c.size(); ++i) check(c[i - 1].score <= c[i].score, "ascending by usage");
        check(pick_clean_candidates(u, elig, 0).empty(), "k = 0: none");
        check(pick_clean_candidates(u, [](size_t) { return false; }, 4).empty(), "nothing eligible: none");
        check(pick_clean_candidates(std::vector<float>{}, elig, 4).empty(), "no counts: none");
        c = pick_clean_candidates(u, elig, 3);
        const auto c2 = pick_clean_candidates(u, elig, 3);
        check(c.size() == c2.size() && c[0].index == c2[0].index && c[2].index == c2[2].index, "deterministic");
        // a random check against a full sort
        Lcg g{7};
        for (int t = 0; t < 200; ++t) {
            std::vector<float> v((size_t) (10 + g.next() % 200));
            for (float& x : v) x = (float) (g.next() % 20);
            std::vector<uint8_t> ok(v.size());
            for (auto& b : ok) b = g.next() % 3 != 0;
            const size_t k = g.next() % 12;
            const auto got = pick_clean_candidates(v, [&](size_t i) { return ok[i] != 0; }, k);
            std::vector<ResidentCleanCand> all;
            for (size_t i = 0; i < v.size(); ++i) if (ok[i]) all.push_back({i, v[i]});
            std::sort(all.begin(), all.end(), [](const ResidentCleanCand& a, const ResidentCleanCand& b) { return a.score != b.score ? a.score < b.score : a.index > b.index; });
            all.resize(std::min(all.size(), k));
            check(got.size() == all.size(), "selection size");
            for (size_t i = 0; i < got.size(); ++i) check(got[i].index == all[i].index, "selection equals the full sort");
        }
    }

    // ---- the proof line
    {
        char buf[200];
        ResidentCleanStats st;
        st.cleans = 12; st.skipped_busy = 3;
        format_resident_clean_line(buf, sizeof buf, 1500, st, 7);
        check(std::strcmp(buf, "resident clean: 1500 slots, 12 cleans, 7 drops of cleaned victims, 3 skipped (busy)") == 0, "the proof line");
    }

    // ---- a window that carries a tier round starts no clean; the next idle one starts K; a staged swap blocks them
    {
        Model m;
        m.plan(40);
        ResidentCleanSpec spec;
        spec.on = true;
        spec.per_window = 4;
        Lcg g{3};
        m.window(spec, 30, true, g, 0);
        check(m.flight.empty() && m.n_started == 0 && m.n_skipped == 1, "a tier-round window: no clean, counted as skipped (busy)");
        m.window(spec, 30, false, g, 0);
        check(m.flight.size() == 4 && m.n_started == 4, "an idle window: K copies in flight");
        for (const auto& f : m.flight) check(m.cleaned[f.idx] == 0 && m.offsets[f.idx] == kNo, "in flight: not yet owned (the planner still sees the expert as unclean)");
        const std::vector<Model::Flight> first = m.flight;
        m.window(spec, 30, false, g, 0);   // the next window start finalises the first four, then starts four more
        check(m.n_clean == 4 && m.flight.size() == 4, "the next window start assigns the first K (ownership only), then starts K more");
        for (const auto& f : first) check(m.cleaned[f.idx] == 1 && m.offsets[f.idx] != kNo && m.bytes_are(m.ram.data() + m.offsets[f.idx], f.idx), "assigned: the slot holds the expert's bytes");
        // the coldest first: the first four are the four coldest unclean experts (usage ascending = rank position descending)
        std::vector<size_t> by_cold;
        for (size_t i = 0; i < m.gpu.size(); ++i) if (m.gpu[i]) by_cold.push_back(i);
        std::sort(by_cold.begin(), by_cold.end(), [&](size_t a, size_t b) { return m.usage[a] != m.usage[b] ? m.usage[a] < m.usage[b] : a > b; });
        std::set<size_t> want(by_cold.begin(), by_cold.begin() + 4), got;
        for (const auto& f : first) got.insert(f.idx);
        check(want == got, "the first window cleans the four coldest GPU-held experts");
        std::set<size_t> next4(by_cold.begin() + 4, by_cold.begin() + 8), got2;
        for (const auto& f : m.flight) got2.insert(f.idx);
        check(next4 == got2, "the second window cleans the next four coldest (the cleaned ones are no longer eligible)");
        m.finalize(g, 0);
        check(m.n_clean == 8, "finalised");
        // budget: left = budget - cleans
        for (int w = 0; w < 20; ++w) m.window(spec, 12, false, g, 0);
        m.finalize(g, 0);
        check(m.n_clean == 12, "the budget of 12 is respected exactly");
        // an in-flight clean beside a staged swap is refused by the allowance
        check(resident_clean_allowance(spec, false, true, false, 5) == 0, "staged swaps block new cleans");
    }

    // ---- the ownership model: random swaps + cleans
    std::printf("resident_clean_test: random tier swaps and cleans\n");
    int64_t total_rounds = 0, runs = 0, total_cleans = 0, total_dropped_cleaned = 0, saved_cb_sum = 0;
    int64_t overlap_cleans = 0, overlap_evicted = 0, overlap_runs = 0;
    for (const uint64_t pool_n : {24ull, 200ull})
        for (const int64_t budget : {int64_t(10), int64_t(60), int64_t(200)})
            for (const int K : {1, 4, 16})
                for (const uint64_t seed : {1ull, 2ull}) {
                    if (budget == 60 || K == 16) {   // the overlap mode (a clean may be in flight across a tier round) on part of the grid
                        const Out ov = run(pool_n, budget, K, 12000, seed * 104729 + pool_n, true, false, true);
                        total_rounds += ov.rounds; ++runs; ++overlap_runs;
                        overlap_cleans += ov.cleans; overlap_evicted += ov.cancel_evicted;
                        check(ov.cleans > 0 && ov.drops_cleaned > 0, "overlap: cleans and drops of cleaned victims");
                        check(ov.cleans <= std::min<int64_t>(budget, (int64_t) pool_n), "overlap: cleans bounded by min(budget, pool)");
                    }
                    if (budget == 60) continue;
                    const Out on = run(pool_n, budget, K, 12000, seed * 7919 + pool_n, true, pool_n == 200 && budget == 200 && K == 4 && seed == 1);
                    const Out off = run(pool_n, budget, K, 12000, seed * 7919 + pool_n, false, false);
                    total_rounds += on.rounds; ++runs;
                    total_cleans += on.cleans; total_dropped_cleaned += on.drops_cleaned;
                    check(on.cleans <= std::min<int64_t>(budget, (int64_t) pool_n), "cleans bounded by min(budget, pool)");
                    check(on.cleans > 0, "the cleaner cleans something over 12,000 rounds");
                    // copy backs avoided: the plain run has no cleaner; every cleaned victim that was dropped is a swap that would have copied back
                    check(on.drops_cleaned > 0, "copy-backs avoided (drops of cleaned victims) > 0");
                    saved_cb_sum += (off.cb + off.spare) - (on.cb + on.spare);
                    check(off.cleans == 0 && off.drops_cleaned == 0 && off.cancels == 0, "off: no cleans");
                }
    std::printf("  %lld runs, %lld rounds, %lld cleans, %lld drops of cleaned victims; copy backs + spare swaps saved vs plain (sum over runs): %lld\n",
                (long long) runs, (long long) total_rounds, (long long) total_cleans, (long long) total_dropped_cleaned, (long long) saved_cb_sum);
    std::printf("  overlap mode: %lld runs, %lld cleans, %lld copies cancelled because the round evicted the expert meanwhile\n", (long long) overlap_runs,
                (long long) overlap_cleans, (long long) overlap_evicted);
    check(overlap_runs > 0 && overlap_evicted > 0, "overlap: a clean in flight across a round whose swap evicts the expert is cancelled (the path is exercised)");
    check(total_rounds >= 10000, ">= 10,000 rounds");
    check(saved_cb_sum > 0, "over all runs the cleaner reduces the unclean-victim swaps (copy backs + spare swaps)");
    std::printf("resident_clean_test: %d checks passed\n", checks);
    return 0;
}
