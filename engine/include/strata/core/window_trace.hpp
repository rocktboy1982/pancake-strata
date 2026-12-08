#pragma once
// MOD_PLAN item 64: the shared window trace ("one trace run, ten answers").  STRATA_WINDOW_TRACE=<file> (opt-in) records,
// per verify window, every layer's routing (ids, weights as the doorbell published them, where each entry was served:
// VRAM / PCIe / CPU / skipped) and the window's outcome (rows, drafts accepted, position, wall time).  One format for
// the cache simulator, the seed learner, the DraftPolicy cost fitter, DISCO/SpecFit, AcceptMoE and tail-row replays
// (reader: tools/pancake/trace/wtrace.py).
//   STRATA_WINDOW_TRACE_EVERY=N   keep every N-th window (default 1); the others are dropped before they are written
//   STRATA_WINDOW_TRACE_MAX_MB=M  stop writing at M MiB (default 2048; D is nearly full)
// Layer records are buffered and written with their window's record at commit, so a window is never half in the file.
//
// File: "STWT" u32 version=1, u32 n_layers, u32 n_expert, u32 k.  Then records:
//   layer : u8 1, u8 layer, u8 n_tok, u8 flags (bit0 weights present), then n_tok*k x {i16 id, i8 kind}
//           (kind: 0 VRAM, 1 PCIe, 2 peer/remote, -1 CPU, -2 skipped tail), then n_tok*k f32 weights if bit0
//   window: u8 2, u8 rows (T), u8 accepted (255: a merged prompt window, no drafts), u8 flags, i64 position, f32 ms since the previous window's commit;
//           a window record comes first, then its layer records.  flags bit0 (STRATA_WINDOW_TRACE_TIMING=1, MOD_PLAN B4): 3 more f32 follow the
//           ms field, the window's host timing in ms: GPU-reach wait, per-layer host (pool) time, verify run (the verifier's own accumulators:
//           a window is CPU-critical when pool >= wait, see telemetry.hpp).  Files written without the switch have flags 0 and are unchanged;
//           wtrace.py reads both.  A reader older than B4 must not be given a file written with the switch (its record would be 12 bytes longer).
//   norms:  u8 6, u8 layer, u8 n_tok, u8 0, n_tok*k x f32: the L2 norm of each entry's expert output, NaN where the host did not compute it.
//           Written right after its layer record when STRATA_WINDOW_TRACE_NORMS=1 (generate.cpp drive_pool_multi_impl); readers older
//           than this stop at it (unknown record type 6).  (The old line's later record 6, the target's draft probabilities, is not
//           ported here: if it is, one of the two needs another type number.)
//   Ported 2026-12-02 onto the engine/ layout (items 64 + the corpus recorder's NORMS patch, default off): records 3-5 (drafts, row misses)
//   of the old line's later commits are NOT here; wtrace.py still reads them.
// Only the serve verify windows (drive_pool_multi_impl + the commit in the serve loop) write it.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::core {

class WindowTrace {
public:
    bool on() const { return f_ != nullptr; }

    /// STRATA_WINDOW_TRACE_TIMING=1 (needs STRATA_WINDOW_TRACE): window records carry the host timing (flags bit0).
    bool timing_on() const { return f_ != nullptr && timing_; }

    /// Called once the model's shape is known.  Opens the file if STRATA_WINDOW_TRACE is set.
    void open(int n_layers, int n_expert, int k) {
        if (opened_) return;
        opened_ = true;
        const char* p = std::getenv("STRATA_WINDOW_TRACE");
        if (p == nullptr || p[0] == '\0') return;
        if (const char* e = std::getenv("STRATA_WINDOW_TRACE_EVERY")) every_ = std::max(1, std::atoi(e));
        if (const char* m = std::getenv("STRATA_WINDOW_TRACE_MAX_MB")) cap_ = (int64_t) std::max(1, std::atoi(m)) << 20;
        if (const char* tm = std::getenv("STRATA_WINDOW_TRACE_TIMING")) timing_ = std::atoi(tm) != 0;
        f_ = std::fopen(p, "wb");
        if (f_ == nullptr) { std::fprintf(stderr, "strata: STRATA_WINDOW_TRACE: cannot write %s\n", p); return; }
        const uint32_t hdr[4] = {1u, (uint32_t) n_layers, (uint32_t) n_expert, (uint32_t) k};
        std::fwrite("STWT", 1, 4, f_);
        std::fwrite(hdr, 4, 4, f_);
        bytes_ = 20;
        k_ = k;
        last_ = std::chrono::steady_clock::now();
        std::fprintf(stderr, "strata: STRATA_WINDOW_TRACE: verify windows -> %s (every %d, cap %lld MiB%s)\n", p, every_,
                     (long long) (cap_ >> 20), timing_ ? ", window records carry the host timing (STRATA_WINDOW_TRACE_TIMING)" : "");
    }

    /// One layer of the current window.  `kind` may be null (then every entry reads as CPU), `w` may be null.
    void layer(int layer, int n_tok, const int32_t* ids, const int32_t* kind, const float* w) {
        if (f_ == nullptr || n_tok <= 0 || n_tok > 255 || layer < 0 || layer > 255) return;
        const int n = n_tok * k_;
        const uint8_t h[4] = {1, (uint8_t) layer, (uint8_t) n_tok, (uint8_t) (w != nullptr ? 1 : 0)};
        put(h, 4);
        for (int i = 0; i < n; ++i) {
            const int16_t id = (int16_t) ids[i];
            const int8_t kd = kind != nullptr ? (int8_t) kind[i] : (int8_t) -1;
            put(&id, 2);
            put(&kd, 1);
        }
        if (w != nullptr) put(w, (size_t) n * 4);
    }

    /// Record 6 (STRATA_WINDOW_TRACE_NORMS=1): the L2 norm of each entry's expert output (unweighted, as the pool wrote it), NaN where the
    /// host did not compute the entry.  Call right after layer() for the same layer; buffered with it, dropped with the window.
    /// u8 6, u8 layer, u8 n_tok, u8 0, n_tok * k x f32.
    void norms(int layer, int n_tok, const float* v) {
        if (f_ == nullptr || v == nullptr || n_tok <= 0 || n_tok > 255 || layer < 0 || layer > 255) return;
        const uint8_t h[4] = {6, (uint8_t) layer, (uint8_t) n_tok, 0};
        put(h, 4);
        put(v, (size_t) n_tok * k_ * 4);
    }

    /// The window committed: `rows` rows were verified, `accepted` drafts kept, at sequence position `pos`.  `timing` (3 floats: wait, pool,
    /// run in ms) is written when STRATA_WINDOW_TRACE_TIMING=1 and the caller has it; null: the record is the plain one.
    void commit(int rows, int accepted, int64_t pos, const float* timing = nullptr) {
        if (f_ == nullptr) return;
        const bool tm = timing != nullptr && timing_;
        const int64_t rec = tm ? 28 : 16;
        const auto now = std::chrono::steady_clock::now();
        const float ms = (float) std::chrono::duration<double, std::milli>(now - last_).count();
        last_ = now;
        const bool keep = (windows_++ % every_) == 0;
        if (keep && !buf_.empty() && bytes_ + (int64_t) buf_.size() + rec <= cap_) {
            // the window record first, then its layers (straight to the file: buf_ holds the layers)
            const uint8_t h[4] = {2, (uint8_t) std::min(rows, 255), (uint8_t) (accepted < 0 ? 255 : std::min(accepted, 254)), (uint8_t) (tm ? 1 : 0)};
            std::fwrite(h, 1, 4, f_);
            std::fwrite(&pos, 8, 1, f_);
            std::fwrite(&ms, 4, 1, f_);
            if (tm) std::fwrite(timing, 4, 3, f_);
            std::fwrite(buf_.data(), 1, buf_.size(), f_);
            bytes_ += rec + (int64_t) buf_.size();
            if ((windows_ & 63) == 0) std::fflush(f_);
        } else if (keep && bytes_ + (int64_t) buf_.size() + rec > cap_ && !capped_) {
            capped_ = true;
            std::fprintf(stderr, "strata: STRATA_WINDOW_TRACE reached its cap (%lld MiB): no more windows written\n",
                         (long long) (cap_ >> 20));
        }
        buf_.clear();
    }

    /// A window that ended without a commit (an error, a cancelled request): its layers are dropped.
    void drop() { buf_.clear(); }

    ~WindowTrace() {
        if (f_ != nullptr) std::fclose(f_);
    }

private:
    void put(const void* p, size_t n) {
        const uint8_t* b = (const uint8_t*) p;
        buf_.insert(buf_.end(), b, b + n);
    }
    std::FILE* f_ = nullptr;
    bool opened_ = false, capped_ = false, timing_ = false;
    int every_ = 1, k_ = 10;
    int64_t cap_ = (int64_t) 2048 << 20, bytes_ = 0, windows_ = 0;
    std::vector<uint8_t> buf_;
    std::chrono::steady_clock::time_point last_{};
};

inline WindowTrace& window_trace() {
    static WindowTrace t;
    return t;
}

}  // namespace strata::core
