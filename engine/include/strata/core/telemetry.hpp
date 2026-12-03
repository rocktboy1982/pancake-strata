#pragma once
// MOD_PLAN B4 (transfer + architecture program): STRATA_TELEMETRY=1 (opt-in, default off, class E0: it only observes).
//
// The numbers the harness used to derive by parsing logs become engine telemetry: per request, the VRAM hit rate and the PCIe
// share (the same counters the existing "decode expert cache hit rate" line prints), the share of routed entries by tier
// (VRAM / PCIe / peer / CPU / skipped), the rows-per-window histogram, the expert union of a verify window (distinct experts one
// layer reads for M rows: the input of the EcoSpec / EVICT cost line), the experts the caps skipped this request (ECAP,
// the tail skip, the weight skip) and, per window, whether the CPU pool was the critical path.  Emitted as one stderr line at
// the request end ("strata telemetry: ..."), two additive key=value fields on the DONE line (union_mean, cpu_critical_pct) and a
// "telemetry" block of GET /v1/status.  No second trace format: the routing trace stays the STWT file (window_trace.hpp).
//
// Cost: no new sync, no kernel, no launch.  The engine already computes each entry's placement (kind) in the verify-window
// dispatch; this class only reads that array after the layer returned.  Per layer: one pass over n_tok * k ints (<= ~160)
// and a handful of relaxed adds.  With the switch off every call site is `if (telemetry().on())`: one predictable branch.
//
// CPU critical window (the definition used here, written down so a reader can reproduce it): in a verify window the host first
// runs its per-layer work (the pool: plan + activation quantisation + jobs + CPU expert compute = Verifier::ms_pool) and then
// waits for the GPU to reach the doorbell (ms_wait).  A window is CPU-critical when the pool's time is at least the wait that
// followed it: the host path finished after (or as late as) the GPU path.  cpu_exposed is the pool's share of the decode time,
// the number STRATA_DECODE_TIMING prints as "per-layer host / ms per window" (T-2008's 12.4%).
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::core {

/// Cumulative cap counters of the engine (read at the request's start and end; the request's share is the difference).
struct TelemetryCaps {
    int64_t ecap_experts = 0;    // STRATA_VERIFY_ECAP: distinct experts skipped
    int64_t ecap_entries = 0;
    int64_t tail_experts = 0;    // STRATA_ROUTE_TAIL_SKIP
    int64_t tail_entries = 0;
    int64_t wskip_experts = 0;   // STRATA_MISS_BUDGET (weight-based skips)
};

/// The existing per-request counters (generate.cpp: req_hits, req_look, req_offload).
struct TelemetryCounters {
    int64_t hits = 0, lookups = 0, offloaded = 0;
};

/// One verify window's host timing (ms): the verifier's own accumulators around ver.run (no GPU call).
struct TelemetryWindowTiming {
    bool have = false;
    double wait_ms = 0, pool_ms = 0, run_ms = 0;
};

class RequestTelemetry {
public:
    static constexpr int kMaxRows = 16;      // rows-per-window histogram 1..16 (more rows count in 16)
    static constexpr int kTiers = 5;         // VRAM, PCIe, peer/remote, CPU, skipped
    static constexpr int kUnionBins = 65;    // per-layer union size 0..63, bin 64 = 64 or more
    static constexpr int kLineM = 12;        // union[M=1..12] in the line

    /// kind as window_trace.hpp: 0 VRAM, 1 PCIe, 2 peer/remote, -1 CPU, -2 skipped tail.  -1 for any other value.
    static int tier_of_kind(int kind) {
        switch (kind) {
            case 0: return 0;
            case 1: return 1;
            case 2: return 2;
            case -1: return 3;
            case -2: return 4;
            default: return -1;
        }
    }
    static bool env_on(const char* v) { return v != nullptr && v[0] != '\0' && std::atoi(v) != 0; }

    bool on() const { return on_; }
    void enable(bool v) { on_ = v; }
    void init_from_env() { on_ = env_on(std::getenv("STRATA_TELEMETRY")); }

    /// A request's decode starts: clear the request's counters, remember the cap counters.
    void begin_request(const TelemetryCaps& caps) {
        if (!on_) return;
        for (auto& c : rows_hist_) c.clear();
        for (auto& c : union_sum_m_) c.clear();
        for (auto& c : layers_m_) c.clear();
        for (auto& c : union_hist_) c.clear();
        for (auto& c : entries_) c.clear();
        for (auto& c : distinct_) c.clear();
        windows_.clear(); windows_all_.clear(); timed_.clear(); critical_.clear();
        wait_us_.clear(); pool_us_.clear(); run_us_.clear();
        caps0_ = caps;
        drop_window();
        ++req_id_;
    }

    /// One layer of the current window (the decode thread): `ids` and `kind` are n_tok * k entries (kind may be null: then no tier is
    /// counted), `blob_bytes` the bytes of one expert (0 = unknown: no bytes are reported).
    void layer(int n_expert, int n_tok, int k, const int32_t* ids, const int32_t* kind, int64_t blob_bytes) {
        if (!on_ || n_tok <= 0 || k <= 0 || n_expert <= 0 || ids == nullptr) return;
        if (stamp_.size() != (size_t) n_expert) { stamp_.assign((size_t) n_expert, 0u); gen_ = 0; }
        if (++gen_ == 0) { std::fill(stamp_.begin(), stamp_.end(), 0u); gen_ = 1; }
        const int n = n_tok * k;
        int uni = 0;
        for (int i = 0; i < n; ++i) {
            const int t = kind != nullptr ? tier_of_kind(kind[i]) : -1;
            if (t >= 0) ++cur_entries_[t];
            const int32_t id = ids[i];
            if (id < 0 || id >= n_expert) continue;
            if (stamp_[(size_t) id] != gen_) {
                stamp_[(size_t) id] = gen_;
                ++uni;
                if (t >= 0) ++cur_distinct_[t];
            }
        }
        cur_unions_.push_back((uint16_t) std::min(uni, 65535));
        if (blob_bytes > 0) blob_bytes_ = blob_bytes;
    }

    /// The window never committed (an error, a cancel): its layers are dropped.
    void drop_window() {
        cur_unions_.clear();
        for (auto& v : cur_entries_) v = 0;
        for (auto& v : cur_distinct_) v = 0;
    }

    /// The window committed with `rows` rows.  A merged first window carries prompt rows, not drafts: it is dropped.
    void window_end(int rows, bool merged, const TelemetryWindowTiming& tm) {
        if (!on_) return;
        if (merged) { drop_window(); return; }
        windows_all_.add(1);
        if (tm.have) {
            timed_.add(1);
            wait_us_.add(us(tm.wait_ms));
            pool_us_.add(us(tm.pool_ms));
            run_us_.add(us(tm.run_ms));
            if (tm.pool_ms >= tm.wait_ms) critical_.add(1);
        }
        if (cur_unions_.empty()) { drop_window(); return; }   // a window the multi path did not route (nothing to count)
        const int m = std::clamp(rows, 1, kMaxRows);
        int64_t usum = 0;
        for (uint16_t u : cur_unions_) {
            usum += u;
            union_hist_[std::min<int>(u, kUnionBins - 1)].add(1);
        }
        windows_.add(1);
        rows_hist_[m].add(1);
        union_sum_m_[m].add(usum);
        layers_m_[m].add((int64_t) cur_unions_.size());
        for (int t = 0; t < kTiers; ++t) {
            entries_[t].add(cur_entries_[t]);
            distinct_[t].add(cur_distinct_[t]);
        }
        drop_window();
    }

    struct Snapshot {
        int64_t windows = 0, windows_all = 0, timed = 0, critical = 0;
        int64_t rows_hist[kMaxRows + 1] = {};
        int64_t union_sum_m[kMaxRows + 1] = {}, layers_m[kMaxRows + 1] = {};
        int64_t union_hist[kUnionBins] = {};
        int64_t entries[kTiers] = {}, distinct[kTiers] = {};
        double wait_ms = 0, pool_ms = 0, run_ms = 0;
        int64_t blob_bytes = 0;
        TelemetryCaps caps;     // the request's share
        long long req = 0;
        // derived
        int64_t layer_windows() const { int64_t s = 0; for (int m = 1; m <= kMaxRows; ++m) s += layers_m[m]; return s; }
        double union_mean() const {   // distinct experts per layer-window, over every window of the request (-1: none)
            int64_t u = 0, l = 0;
            for (int m = 1; m <= kMaxRows; ++m) { u += union_sum_m[m]; l += layers_m[m]; }
            return l > 0 ? (double) u / (double) l : -1.0;
        }
        double union_mean_rows(int m) const { return m >= 1 && m <= kMaxRows && layers_m[m] > 0 ? (double) union_sum_m[m] / (double) layers_m[m] : -1.0; }
        int64_t entries_total() const { int64_t s = 0; for (int t = 0; t < kTiers; ++t) s += entries[t]; return s; }
        double tier_pct(int t) const { const int64_t e = entries_total(); return e > 0 ? 100.0 * (double) entries[t] / (double) e : -1.0; }
        double cpu_critical_pct() const { return timed > 0 ? 100.0 * (double) critical / (double) timed : -1.0; }
        double cpu_exposed_pct(double decode_ms) const { return decode_ms > 0 && timed > 0 ? 100.0 * pool_ms / decode_ms : -1.0; }
        int64_t tier_bytes(int t) const { return blob_bytes > 0 ? distinct[t] * blob_bytes : -1; }
    };

    Snapshot snapshot(const TelemetryCaps& caps_now) const {
        Snapshot s;
        s.windows = windows_.get(); s.windows_all = windows_all_.get(); s.timed = timed_.get(); s.critical = critical_.get();
        for (int m = 0; m <= kMaxRows; ++m) {
            s.rows_hist[m] = rows_hist_[m].get();
            s.union_sum_m[m] = union_sum_m_[m].get();
            s.layers_m[m] = layers_m_[m].get();
        }
        for (int b = 0; b < kUnionBins; ++b) s.union_hist[b] = union_hist_[b].get();
        for (int t = 0; t < kTiers; ++t) { s.entries[t] = entries_[t].get(); s.distinct[t] = distinct_[t].get(); }
        s.wait_ms = (double) wait_us_.get() / 1000.0;
        s.pool_ms = (double) pool_us_.get() / 1000.0;
        s.run_ms = (double) run_us_.get() / 1000.0;
        s.blob_bytes = blob_bytes_;
        s.caps.ecap_experts = caps_now.ecap_experts - caps0_.ecap_experts;
        s.caps.ecap_entries = caps_now.ecap_entries - caps0_.ecap_entries;
        s.caps.tail_experts = caps_now.tail_experts - caps0_.tail_experts;
        s.caps.tail_entries = caps_now.tail_entries - caps0_.tail_entries;
        s.caps.wskip_experts = caps_now.wskip_experts - caps0_.wskip_experts;
        s.req = req_id_;
        return s;
    }

    /// The additive DONE-line fields (key=value, leading space), "" when there is nothing to say.  An older server ignores them.
    static std::string done_fields(const Snapshot& s) {
        std::string out;
        char b[96];
        if (s.windows > 0) {
            std::snprintf(b, sizeof b, " union_mean=%.2f", s.union_mean());
            out += b;
        }
        if (s.timed > 0) {
            std::snprintf(b, sizeof b, " cpu_critical_pct=%.1f", s.cpu_critical_pct());
            out += b;
        }
        return out;
    }

    /// The request-end line, without the newline.  hit / pcie come from `c` (the counters the existing line prints), the tier
    /// shares and everything else from the window records.  tools/pancake/telemetry_parse.py reads exactly this.
    static std::string format_line(const Snapshot& s, long long tokens, const TelemetryCounters& c, double decode_ms) {
        std::string o;
        char b[160];
        auto pct = [&](double v) { if (v < 0) return std::string("na"); char t[32]; std::snprintf(t, sizeof t, "%.1f%%", v); return std::string(t); };
        std::snprintf(b, sizeof b, "strata telemetry: req=%lld tokens=%lld windows=%lld", s.req, tokens, (long long) s.windows);
        o += b;
        if (s.windows_all != s.windows) { std::snprintf(b, sizeof b, " windows_all=%lld", (long long) s.windows_all); o += b; }
        const double hit = c.lookups > 0 ? 100.0 * (double) c.hits / (double) c.lookups : -1.0;
        const int64_t routed = c.lookups + c.offloaded;
        const double pc = routed > 0 ? 100.0 * (double) c.offloaded / (double) routed : -1.0;
        o += " hit=" + pct(hit) + " pcie=" + pct(pc) + " cpu=" + pct(s.tier_pct(3)) + " skip=" + pct(s.tier_pct(4));
        std::snprintf(b, sizeof b, " entries[vram/pcie/peer/cpu/skip]=%lld/%lld/%lld/%lld/%lld", (long long) s.entries[0],
                      (long long) s.entries[1], (long long) s.entries[2], (long long) s.entries[3], (long long) s.entries[4]);
        o += b;
        o += " union[M=1.." + std::to_string(kLineM) + "]=";
        for (int m = 1; m <= kLineM; ++m) {
            const double u = s.union_mean_rows(m);
            if (u < 0) std::snprintf(b, sizeof b, "%s-", m > 1 ? "/" : "");
            else std::snprintf(b, sizeof b, "%s%.2f", m > 1 ? "/" : "", u);
            o += b;
        }
        o += " rows[M=1.." + std::to_string(kLineM) + "+]=";
        for (int m = 1; m <= kLineM; ++m) {
            int64_t v = s.rows_hist[m];
            if (m == kLineM) for (int j = kLineM + 1; j <= kMaxRows; ++j) v += s.rows_hist[j];   // the last bin takes the larger windows
            std::snprintf(b, sizeof b, "%s%lld", m > 1 ? "/" : "", (long long) v);
            o += b;
        }
        const double um = s.union_mean();
        if (um >= 0) { std::snprintf(b, sizeof b, " union_mean=%.2f", um); o += b; }
        if (s.timed > 0) {
            std::snprintf(b, sizeof b, " cpu_critical_windows=%.1f%% cpu_exposed=%s wait_ms=%.2f pool_ms=%.2f", s.cpu_critical_pct(),
                          pct(s.cpu_exposed_pct(decode_ms)).c_str(), s.wait_ms / (double) s.timed, s.pool_ms / (double) s.timed);
            o += b;
        }
        if (s.blob_bytes > 0) {
            std::snprintf(b, sizeof b, " bytes_mb[vram/pcie/peer/cpu/skip]=%.0f/%.0f/%.0f/%.0f/%.0f", (double) s.tier_bytes(0) / 1e6,
                          (double) s.tier_bytes(1) / 1e6, (double) s.tier_bytes(2) / 1e6, (double) s.tier_bytes(3) / 1e6,
                          (double) s.tier_bytes(4) / 1e6);
            o += b;
        }
        std::snprintf(b, sizeof b, " ecap=%lld tail=%lld wskip=%lld", (long long) s.caps.ecap_experts, (long long) s.caps.tail_experts,
                      (long long) s.caps.wskip_experts);
        o += b;
        return o;
    }

private:
    struct Ctr {   // a relaxed counter: one add per event
        std::atomic<int64_t> v;
        Ctr() : v(0) {}
        void add(int64_t x) { v.fetch_add(x, std::memory_order_relaxed); }
        int64_t get() const { return v.load(std::memory_order_relaxed); }
        void clear() { v.store(0, std::memory_order_relaxed); }
    };
    static int64_t us(double ms) { return (int64_t) std::llround(ms * 1000.0); }

    bool on_ = false;
    long long req_id_ = 0;
    TelemetryCaps caps0_;
    int64_t blob_bytes_ = 0;
    Ctr windows_, windows_all_, timed_, critical_, wait_us_, pool_us_, run_us_;
    Ctr rows_hist_[kMaxRows + 1], union_sum_m_[kMaxRows + 1], layers_m_[kMaxRows + 1];
    Ctr union_hist_[kUnionBins], entries_[kTiers], distinct_[kTiers];
    // the window being built (decode thread only)
    std::vector<uint16_t> cur_unions_;
    int64_t cur_entries_[kTiers] = {}, cur_distinct_[kTiers] = {};
    std::vector<uint32_t> stamp_;
    uint32_t gen_ = 0;
};

inline RequestTelemetry& telemetry() {
    static RequestTelemetry t;
    return t;
}

}  // namespace strata::core
