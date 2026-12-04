// include/strata/core/tail_renorm.hpp - when STRATA_ROUTE_TAIL_RENORM=1 takes effect, and the words the engine prints about it.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// STRATA_ROUTE_TAIL_RENORM=1 (opt-in, LOSSY like the skip it rides on, default off): with STRATA_ROUTE_TAIL_SKIP=R > 0 a missed expert that every token of
// a verify window routes only at rank >= R is neither copied nor computed (a zero row).  The router's ten weights sum to 1 (top-10 softmax renormalised
// over the ten), so a skipped expert removes its weight share from the layer output.  With the renorm each token row's surviving weights are scaled by
// (sum of all ten) / (sum of the survivors), so the row's total routed weight is as the router gave it; the skipped expert's contribution is dropped
// either way.  The rule itself is `renormalize_tail_skipped_weights` (device_hits_plan.hpp; the device twin is kernels::route_tail_renorm, same float
// operation order).  This header only decides whether the launch happens.  Unset: nothing here runs, the window is byte-identical.
#pragma once

#include "strata/core/device_hits_plan.hpp"

namespace strata::core {

/// What STRATA_ROUTE_TAIL_RENORM does in this process (decided once from the environment and the skip rank).
enum class TailRenormMode {
    Off,          ///< not set (or 0): nothing
    NoSkip,       ///< set, but STRATA_ROUTE_TAIL_SKIP is 0: no expert is skipped, so there is nothing to rescale
    RouteFast,    ///< set, but STRATA_ROUTE_FAST publishes the weights to the host inside the router launch, BEFORE the rescale: refused
    On,           ///< set, and the renorm kernel runs after the router of every verify layer that can skip
};

/// `env_on`: route_tail_renorm_env_on(getenv("STRATA_ROUTE_TAIL_RENORM")); `tail_rank`: tail_skip_rank(); `route_fast`: the fused router+publish launch
/// of this window (STRATA_ROUTE_FAST) is taken.  Pure.
inline TailRenormMode tail_renorm_mode(bool env_on, int tail_rank, bool route_fast) {
    if (!env_on) return TailRenormMode::Off;
    if (tail_rank <= 0) return TailRenormMode::NoSkip;
    if (route_fast) return TailRenormMode::RouteFast;
    return TailRenormMode::On;
}

/// The one startup line (nullptr when nothing is to be said: the switch is not set).
inline const char* tail_renorm_startup_text(TailRenormMode m) {
    switch (m) {
        case TailRenormMode::NoSkip:
            return "STRATA_ROUTE_TAIL_RENORM=1 has no effect: STRATA_ROUTE_TAIL_SKIP is 0, so no expert is skipped";
        case TailRenormMode::RouteFast:
            return "STRATA_ROUTE_TAIL_RENORM=1 is NOT taken with STRATA_ROUTE_FAST (its router launch publishes the weights before the rescale)";
        case TailRenormMode::On:
            return "STRATA_ROUTE_TAIL_RENORM=1 is ON (LOSSY): the weights of the experts a tail skip leaves in a token row are scaled up so the row's "
                   "routed weight sum is the router's; answers differ from the plain tail skip";
        case TailRenormMode::Off: break;
    }
    return nullptr;
}

}  // namespace strata::core
