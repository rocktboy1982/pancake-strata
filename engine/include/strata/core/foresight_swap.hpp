#pragma once
// Foresight swap space (opt-in: STRATA_FS_SLOTS > 0; unset = nothing here exists and the engine is unchanged).
//
// A few VRAM slots per layer on each card, apart from the expert cache, refilled on their own copy stream with experts
// that just missed.  The verify pool asks, for every expert it would otherwise give the CPU, whether that expert sits
// in a slot whose copy has landed; if so the expert becomes a plain GPU group (kind 0) pointing at the slot, exactly
// like a cache hit - the grouped kernel reads whatever address the plan carries, so no kernel changes.  The host pool
// decides and the GPU follows the plan, so both always agree on who computes an expert.
//
// Safety: a slot is refilled only when every window that may have read it has finished: each plan reference stamps
// the slot with the count of finished verify windows, and a slot is reusable once `depth` more windows finished
// (STRATA_FS_DEPTH, default 4; --pipeline-windows 2 keeps at most two windows in flight).  A copy that has not landed
// is simply not used (the CPU computes the expert as before).  Not with STRATA_VERIFY_DEVICE_PLAN (the device would
// plan resident layers without the host).
//
// With STRATA_FS_AHEAD=1 (default 1 when the swap space is on) the router look-ahead (RouterLookahead, one layer ahead on the
// previous layer's MoE input) also feeds the slots, not only the page warming of the file tier.
//
// Switches: STRATA_FS_SLOTS (per layer and card), STRATA_FS_BUDGET (copies per card per finished window, default 32),
// STRATA_FS_ADMIT (misses within the last 4 windows before an expert is copied, default 1), STRATA_FS_DEPTH,
// STRATA_FS_VERIFY=1 (test mode: every slot is read back and compared with its source the first time it is used).
//
// Ring mode (opt-in: STRATA_FS_RING=N, instead of STRATA_FS_SLOTS; one GPU, one window in flight, no --batch).  The
// per-layer slots above cost cache slots and copy what just missed; the ring is N slots that all layers share, and it
// copies predictions only:
//   - the verify window applies layer l + 1's router to layer l's MoE input on the GPU, behind layer l's doorbell
//     (Verifier::set_router_ahead), so no CPU thread computes routers beside the expert pool;
//   - the picks are used when the pool has finished layer l, so the copies run while the CPU and RAM are idle;
//   - a prediction is copied only when its class was right often enough so far (STRATA_FS_RING_MIN, percent, default
//     40), at most STRATA_FS_RING_COPIES (default 2) copies in flight;
//   - a slot is free again two pool calls after the plan that named it (fs_ring::slot_free), so the ring turns over
//     many times in one window.
// A copy that has not landed when its layer is planned is not used, as above.  The router's own picks and weights are
// never changed; as with the PCIe share, only the processor that computes an expert changes.
//
// (the idea of the affinity table below is ExFlow's, a paper; no code taken)
// STRATA_FS_AFFINITY=P (opt-in, either mode): a count table of which experts of layer l + 1 followed those of layer l adds up
// to P predictions a layer (fs_ring::Affinity).  In ring mode they pass the same gate, as classes of their own.
#include "strata/core/foresight_ring.hpp"
#include "strata/core/route_memory.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::core {

class ExpertSource;

struct ForesightSwap {
    struct Slot {
        int32_t expert = -1;
        bool ready = false;                  ///< the copy has landed (dispatch thread only)
        bool loading = false;                ///< a copy is assigned and not yet seen landed (dispatch thread only)
        std::atomic<bool> issued{false};     ///< the filler has queued the copy and recorded `ev`
        uint64_t last_ref = 0;               ///< finished-window count when a plan last pointed here
        unsigned long long dptr = 0;         ///< the slot's device address
        const uint8_t* src = nullptr;        ///< the host blob being copied in
        uint64_t bytes = 0;
        void* ev = nullptr;                  ///< cudaEvent_t on the layer's card
        int32_t layer = -1;                  ///< ring mode: the layer of `expert`
        bool landed = false;                 ///< ring mode: the copy is no longer in flight (`take` still sets `ready`)
        bool used = false;                   ///< ring mode: a plan has named this copy
    };

    int slots = 0, budget = 32, admit = 1, depth = 4;
    int64_t n_layers = 0, n_expert = 0;
    std::unique_ptr<Slot[]> slot;            ///< n_layers x slots
    std::vector<int16_t> where;              ///< (layer, expert) -> slot in its layer, -1
    std::vector<uint8_t> miss_cnt;           ///< STRATA_FS_ADMIT > 1: recent misses per (layer, expert)
    std::vector<uint64_t> miss_at;
    std::vector<int> layer_card, layer_dev;
    std::vector<void*> card_stream;          ///< cudaStream_t per card
    std::vector<void*> card_mem;             ///< the slots' allocation per card
    std::vector<int> card_dev;
    std::vector<uint64_t> card_round;
    std::vector<int> card_used;
    std::atomic<uint64_t> completed{0};      ///< finished verify windows (the serve loops count them)
    std::atomic<bool> failed{false};
    // counters (dispatch thread)
    uint64_t hits = 0, wait_hits = 0, copies = 0, busy = 0, over_budget = 0, pending = 0, predicted = 0;   // (under smu_)
    bool verify = false;                     ///< STRATA_FS_VERIFY=1: read every landed slot back and compare (slow, tests)
    bool wait_inflight = false;              ///< STRATA_KQP_SPILL=1: sync in-flight DMA instead of duplicating PCIe copy
    uint64_t verify_ok = 0, verify_bad = 0;
    uint64_t dropped = 0;                    ///< slots dropped because an exchange moved their expert's bytes (under smu_)
    static constexpr int16_t kHeld = -2;     ///< `where`: an exchange is moving this expert's bytes, no copy now (#2134)
    static constexpr int32_t kDropped = -2;  ///< Slot::expert: dropped by `hold`, reusable under the same depth rule

    int affinity = 0;                        ///< STRATA_FS_AFFINITY: predictions a layer from the count table; 0 = off
    fs_ring::Affinity aff;                   ///< (under smu_)
    uint64_t a_pred = 0, a_right = 0, a_copies = 0;   ///< (under smu_) its predictions, the right ones (ring mode), its copies

    // ---- ring mode (under smu_, except `calls`, which the filler also polls)
    int ring = 0;                            ///< STRATA_FS_RING: slots shared by all layers; 0 = slots per layer
    int ring_copies = 2;                     ///< STRATA_FS_RING_COPIES: copies in flight at most
    float ring_min = 0.40f;                  ///< STRATA_FS_RING_MIN: the used share a prediction must reach
    std::atomic<uint64_t> calls{0};          ///< pool calls so far: the ring's clock
    fs_ring::Gate gate;
    uint64_t r_layers = 0, r_pred = 0, r_right = 0, r_miss = 0;      ///< predicted layers, predictions, right ones, misses of those layers
    uint64_t r_used = 0, r_cancelled = 0, r_gated = 0, r_capped = 0, r_unpinned = 0, r_nopick = 0;

    /// Ring mode: `n` slots of the largest expert's size on `device`, and the filler.
    bool init_ring(int n, int64_t layers, int64_t experts, int device, std::string& err);
    /// Ring mode, the pool as it starts to plan `layer`.
    void layer_begin(int64_t layer);
    /// Ring mode, the pool when it has finished `layer`: score this layer's predictions, then copy the next layer's.
    /// `picks`: [n_tok][k] in mapped memory, written by the GPU, -1 = not written yet; null = none.  The next
    /// layer_begin sets them to -1 again.  `win_pos`, `win_rows`: the whole window, for the route memory (0 rows: not asked).
    /// `last` is false for a window's first token group: the next layer is predicted once, when both are done.
    void layer_done(ExpertSource* src, int64_t layer, int32_t* picks, int64_t n_tok, int64_t k, const int32_t* host_res,
                    int64_t win_pos = 0, int64_t win_rows = 0, bool last = true);
    RouteMemory* mem = nullptr;              ///< STRATA_ROUTE_MEM: what each position of the context was routed to; null = off
    uint64_t r_who[fs_ring::kWitnesses][2] = {};   ///< predictions and right ones: router look-ahead, route memory, both

    /// STRATA_FS_AFFINITY, the pool once per layer with the window's distinct experts, after its own `take`s.  The slots per
    /// layer copy the next layer's experts at once; the ring adds them to the router's picks.
    void note_layer(ExpertSource* src, int64_t layer, const int32_t* ex, int n, const int32_t* host_res);

    /// Allocates the slots on each card and starts the filler.  `card_of_layer[l]` indexes `devices` (CUDA ids).
    bool init(int slots_per_layer, int64_t layers, int64_t experts, const std::vector<int>& card_of_layer,
              const std::vector<int>& devices, std::string& err);
    ~ForesightSwap();

    /// The pool, for a routed expert that is not in the cache: true and its device address when a landed slot holds it.
    /// If `wait_ev_out != nullptr` and `wait_inflight` is enabled, an already-issued in-flight DMA on `card_stream`
    /// is also returned with its `cudaEvent_t` in `*wait_ev_out` so the caller can synchronize it right before publish
    /// instead of issuing a duplicate PCIe transfer (0-ULP exact, zero wasted PCIe BW).
    bool take(int64_t layer, int32_t expert, unsigned long long& ptr, void** wait_ev_out = nullptr);
    /// Marks a previously returned in-flight event as landed after `cudaEventSynchronize` completed.
    void mark_landed(int64_t layer, int32_t expert);
    /// The pool, for an expert the CPU computes now: maybe copy it into a slot of its layer for the next windows.
    void note_miss(ExpertSource* src, int64_t layer, int32_t expert);
    /// The router look-ahead (any thread), for an expert the next layer's router predicts and no cache holds: maybe copy
    /// it into a slot of that layer now, so that the copy has landed when the layer's plan is made.  One prefetch design
    /// with note_miss (the same slots, budget and reuse rule); a prediction only ever moves bytes, the plan is still made
    /// by the host pool and the model's own router stays authoritative.
    void predict(ExpertSource* src, int64_t layer, int32_t expert);
    /// #2134: the adaptive tier moves this expert's bytes in the RAM copy (an exchange, its two halves or a rotation),
    /// so a copy issued from its old place may land holding another expert's bytes.  Its slot is dropped (never served;
    /// refilled only once `depth` windows finished, like any slot a window may still read; a copy in flight finishes
    /// first) and no copy of it is issued until `unhold`, when its bytes sit at their new place.  Any thread.
    void hold(int64_t layer, int32_t expert);
    void unhold(int64_t layer, int32_t expert);
    std::string report() const;

private:
    void request_locked(ExpertSource* src, int64_t layer, int32_t expert, bool predicted);
    size_t slot_index(int64_t layer, int s) const { return ring > 0 ? (size_t) s : (size_t) (layer * slots + s); }
    int64_t slot_count() const { return ring > 0 ? ring : n_layers * slots; }
    struct Picks {                           ///< picks the GPU had not written when the pool finished: the filler waits
        ExpertSource* src = nullptr;
        int64_t layer = -1, n_tok = 0, k = 0;
        int32_t* ids = nullptr;
        uint64_t call = 0;
        int64_t n_mem = 0;                   ///< rows of mem_ids_ (0: the route memory knows nothing)
        bool split = false;                  ///< the window has two token groups: the copy is read one call later as well
    };
    int32_t mem_ids_[RouteMemory::kMaxRows * 16];   ///< the route memory's forecast for the layer being selected
    void ring_select_locked(const Picks& p, const int32_t* res_row);
    bool ring_cancel(Slot& sl);
    int64_t list_layer_ = -1;                ///< the layer `list_` predicts
    int list_n_ = 0;
    fs_ring::Pred list_[fs_ring::kMaxPred];
    int32_t aff_next_[fs_ring::kMaxPred];    ///< STRATA_FS_AFFINITY in ring mode: its experts of layer aff_layer_
    int aff_n_ = 0;
    int64_t aff_layer_ = -1;
    int32_t* row_ = nullptr;                 ///< the picks of the last layer_done
    int64_t row_n_ = 0;
    Picks late_;                             ///< (under mu_)
    std::vector<int32_t> late_res_;          ///< (under mu_) the residency row of late_.layer
    std::mutex smu_;                         ///< slot, where, card_* and the counters: the pool thread and the look-ahead thread
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<int64_t> queue_;              ///< slot indices whose copy the filler issues
    bool stop_ = false;
    std::thread filler_;
    void fill_loop();
};

ForesightSwap* foresight_swap_from_env(int64_t layers, int64_t experts, const std::vector<int>& card_of_layer,
                                       const std::vector<int>& devices, int auto_slots = 0, int auto_budget = 32,
                                       int auto_depth = 4, bool auto_wait_inflight = false);

/// STRATA_FS_AFFINITY, 0 = off.
int foresight_affinity();
/// STRATA_FS_RING, 0 = off.
int foresight_ring_slots();
/// Ring mode with the slots STRATA_FS_RING asks for; nullptr (and a line that says why) when they cannot be had.
ForesightSwap* foresight_ring_from_env(int64_t layers, int64_t experts, int device);

}  // namespace strata::core
