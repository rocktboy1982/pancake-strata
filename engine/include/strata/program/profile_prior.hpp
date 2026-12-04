// STRATA_PROFILE_PRIOR=<strength> (default off): the learned profile as a prior on the adaptive tier's usage counters at a request's start
// (move-strategies simulator, idea S3: "baseline + Bayesian prior from the learned profile at request starts", +2.0% +-0.8 at B=32, flat over strengths 1-64).
//
// WHAT THE ENGINE DID ALREADY (read in generate.cpp before this was written): the usage counters (drive.d.usage) are NOT reset at a request's start: they
// persist for the life of the server and only decay by --adapt-decay (0.7, or 0.92 in some presets) after every tier round, so after a few rounds the
// previous request's counts are gone and a new unrelated request starts from near zero.  The --expert-profile only places the cache once, at boot;
// nothing seeds the counters from it.  The group-E3 seeder (expert_seed.hpp, STRATA_DOMAIN_PROFILES) seeds from PER-DOMAIN profiles with
// max(usage, score) for R rounds; it is a different source (a profile per domain, a GEN domain= key) and is off unless a directory is given.
// So the generic prior is missing, and this adds only that.
//
// The prior (a pure function, tests/program/profile_prior_test.cpp): the pair at profile rank r is routed about
//     rate(r) = rate0 * (r + 1)^-alpha        entries per window   (rate0 = 0.6, alpha = 0.7: the simulator's rank curve, sum over 6,919 pairs ~ 29)
// and an EWMA counter with decay d that has seen that rate for ever reads rate / (1 - d).  The prior count of a pair is strength * rate(r) / (1 - d)
// (strength = how many times that steady state the prior counts for; the simulator's `s`).  The blend into the counters is
//     usage' = keep * usage + prior          (keep = kProfilePriorKeep = 0: the simulator's reset=prior: the previous request's counts are replaced)
// applied once at the start of a request that does NOT continue the conversation the session holds (the same rule as the seeder: the next turn of a
// conversation keeps its counts), before the seeder and before the prompt is read.  Placement only: which experts the GPU or CPU computes never
// changes a token.  Pairs the profile does not rank get a prior of 0.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace strata::program {

inline constexpr float kProfilePriorRate0 = 0.6f;
inline constexpr float kProfilePriorAlpha = 0.7f;
inline constexpr float kProfilePriorKeep = 0.0f;
inline constexpr float kProfilePriorMaxStrength = 1.0e6f;

/// "" / unset / 0 / off / anything that is not a positive number: off (0).  "<s>": strength s (cut to kProfilePriorMaxStrength).
inline float parse_profile_prior(const char* v) {
    if (v == nullptr || v[0] == '\0') return 0.0f;
    char* end = nullptr;
    const double x = std::strtod(v, &end);
    if (end == v || *end != '\0' || !(x > 0.0)) return 0.0f;
    return x > (double) kProfilePriorMaxStrength ? kProfilePriorMaxStrength : (float) x;
}

/// Expected routed entries per window of the pair at 0-based profile rank `rank`.
inline float profile_prior_rate(int64_t rank) {
    if (rank < 0) return 0.0f;
    return kProfilePriorRate0 * std::pow((float) (rank + 1), -kProfilePriorAlpha);
}

/// The prior counts per (layer, expert) pair, n_layers x n_expert, from `ranked` (hottest first): strength * rate(rank) / (1 - decay).  Pairs outside the
/// geometry and repeats (the first occurrence ranks) are skipped; unranked pairs are 0.  `decay` outside (0, 1) is taken as 0.7 (the tier's default).
inline std::vector<float> make_profile_prior(const std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t n_layers, int64_t n_expert,
                                             float strength, float decay) {
    std::vector<float> prior((size_t) std::max<int64_t>(0, n_layers * n_expert), 0.0f);
    if (!(strength > 0.0f) || n_layers <= 0 || n_expert <= 0) return prior;
    if (!(decay > 0.0f && decay < 1.0f)) decay = 0.7f;
    const float scale = strength / (1.0f - decay);
    std::vector<uint8_t> seen(prior.size(), 0);
    int64_t rank = 0;
    for (const auto& p : ranked) {
        if (p.first < 0 || p.first >= n_layers || p.second < 0 || p.second >= n_expert) continue;
        const size_t i = (size_t) p.first * (size_t) n_expert + (size_t) p.second;
        if (seen[i]) continue;
        seen[i] = 1;
        prior[i] = scale * profile_prior_rate(rank++);
    }
    return prior;
}

/// usage' = keep * usage + prior, in place.  Sizes must match (otherwise nothing changes and false is returned).  keep 0 replaces the counts.
inline bool blend_profile_prior(std::vector<float>& usage, const std::vector<float>& prior, float keep) {
    if (usage.size() != prior.size() || usage.empty()) return false;
    for (size_t i = 0; i < usage.size(); ++i) usage[i] = keep * usage[i] + prior[i];
    return true;
}

}  // namespace strata::program
