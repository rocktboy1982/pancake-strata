#pragma once
// MOD_PLAN phase 11, "Left, ranked" item 4 (group E3 hand-port; the conversation work-set half, STRATA_CONV_WORKSET and
// STRATA_CONV_WORKSET_MATCH, was TESTED NON-POSITIVE on the old line - T-774 no difference, T-814 worse - and is left out):
// seed the adaptive expert tier at a request's start, so it pulls the request's hot experts into VRAM in the first windows
// instead of learning them from misses.  Placement only: which experts the GPU or the CPU computes never changes a token, so the
// output is the same with or without it.  Opt-in, default off; header-only, no GPU (tests/program/expert_seed_test.cpp).
//
//   STRATA_DOMAIN_PROFILES=<dir>  per-domain profiles <dir>/<name>.bin (the --expert-profile format; written by
//                                 tools/pancake/learn_domain_profiles.py).  A request names its domain with the GEN key
//                                 domain=<name> (terminal/serve classify_domain sends it when the same variable is set in the
//                                 server's environment).  The profile's top M pairs (M = the cache's slots) score
//                                 S * (1 - rank / M), and for the first R tier rounds usage = max(usage, score).
//   STRATA_SEED_SCALE=S           the domain seed's top score (default 2), STRATA_SEED_HOLD=R its rounds (default 16).
//
// Old-line offline replay only (tools/pancake/replay_seeding.py, T-398, one trace, four requests): plain tier 81.2% of routed
// entries from VRAM; leave-one-out code profile (S 2, R 16) 82.9%.  CAVEAT: the seed of one domain moves the tier away from the
// next one's set; never measured live.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace strata::program {

class ExpertSeeder {
public:
    struct Config {
        float domain_scale = 2.0f;   ///< STRATA_SEED_SCALE
        int domain_hold = 16;        ///< STRATA_SEED_HOLD (tier rounds)
    };

    /// The switches from the environment (see the top of this file); `dir` is STRATA_DOMAIN_PROFILES or empty.
    static Config from_env(std::string& dir) {
        Config c;
        const char* d = std::getenv("STRATA_DOMAIN_PROFILES");
        dir = d != nullptr ? d : "";
        if (const char* v = std::getenv("STRATA_SEED_SCALE")) c.domain_scale = std::max(0.0f, (float) std::atof(v));
        if (const char* v = std::getenv("STRATA_SEED_HOLD")) c.domain_hold = std::max(0, std::atoi(v));
        return c;
    }

    ExpertSeeder() = default;
    ExpertSeeder(int64_t n_layers, int64_t n_expert, int64_t top_k, Config c)
        : nl_(n_layers), ne_(n_expert), k_(std::max<int64_t>(1, top_k)), cfg_(c) {}

    bool on() const { return !domains_.empty(); }
    size_t domains() const { return domains_.size(); }
    const Config& config() const { return cfg_; }

    /// A domain profile: `ranked` (layer, expert) pairs in the profile's order; the first `top` (the cache's slots) score
    /// scale * (1 - rank / top).  Pairs outside the geometry are skipped.
    void add_domain(const std::string& name, const std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t top) {
        std::vector<float> s((size_t) (nl_ * ne_), 0.0f);
        const int64_t n = std::min<int64_t>(top, (int64_t) ranked.size());
        for (int64_t r = 0; r < n; ++r) {
            const auto& [l, e] = ranked[(size_t) r];
            if (l < 0 || l >= nl_ || e < 0 || e >= ne_) continue;
            s[(size_t) (l * ne_ + e)] = cfg_.domain_scale * (1.0f - (float) r / (float) top);
        }
        domains_[name] = std::move(s);
    }

    /// At a request's start, before its prompt is read.  `outgoing`: the tokens the session holds (the conversation the
    /// previous request left; empty when none).  `prompt`: this request's.  `domain`: its GEN domain= key, or empty.
    /// Returns what it did, for the log ("" = nothing).
    template<class A, class B>
    std::string begin_request(std::vector<float>& usage, const std::vector<A>& prompt, const std::vector<B>& outgoing,
                              const std::string& domain) {
        if (usage.size() != (size_t) (nl_ * ne_) || !on()) return "";
        std::string what;
        // the same conversation goes on (its next turn): the tier holds its working set already (no seed), and its counts
        // go on.  A held domain seed of an earlier turn keeps its remaining rounds.
        if (!outgoing.empty() && same_conversation(outgoing, prompt)) return "";
        hold_ = nullptr;   // another conversation: the previous one's held seed stops
        hold_left_ = 0;
        auto it = domain.empty() ? domains_.end() : domains_.find(domain);
        if (it != domains_.end()) {
            hold_ = &it->second;
            hold_left_ = cfg_.domain_hold;
            if (hold_left_ > 0) max_in(usage, *hold_);
            else for (size_t i = 0; i < usage.size(); ++i) usage[i] += (*hold_)[i];
            what = "domain profile " + domain;
        }
        return what;
    }

    /// True when `prompt` continues the conversation `outgoing` (its next turn): the same rule begin_request applies (also used by
    /// STRATA_PROFILE_PRIOR, profile_prior.hpp).  An empty `outgoing` is no conversation.
    template<class A, class B>
    static bool continues(const std::vector<A>& outgoing, const std::vector<B>& prompt) {
        return !outgoing.empty() && same_conversation(outgoing, prompt);
    }

    /// Right before the tier chooses a round's swaps: a held domain seed is laid under the counts again.
    void round_begin(std::vector<float>& usage) {
        if (usage.size() != (size_t) (nl_ * ne_)) return;
        if (hold_ != nullptr && hold_left_ > 0) {
            max_in(usage, *hold_);
            if (--hold_left_ == 0) hold_ = nullptr;
        }
    }

private:
    // a conversation goes on when the prompt starts with at least half of the outgoing tokens (a next turn keeps all of
    // them, except where the template drops the last turn's reasoning) and at least 64
    static bool covers(size_t kept_len, size_t common) { return common >= 64 && 2 * common >= kept_len; }

    template<class A, class B>
    static size_t common_prefix(const std::vector<A>& a, const std::vector<B>& b) {
        const size_t n = std::min(a.size(), b.size());
        size_t i = 0;
        while (i < n && (int64_t) a[i] == (int64_t) b[i]) ++i;
        return i;
    }

    template<class A, class B>
    static bool same_conversation(const std::vector<A>& outgoing, const std::vector<B>& prompt) {
        return covers(outgoing.size(), common_prefix(outgoing, prompt));
    }

    static void max_in(std::vector<float>& usage, const std::vector<float>& seed) {
        for (size_t i = 0; i < usage.size(); ++i) usage[i] = std::max(usage[i], seed[i]);
    }

    int64_t nl_ = 0, ne_ = 0, k_ = 1;
    Config cfg_;
    std::map<std::string, std::vector<float>> domains_;
    const std::vector<float>* hold_ = nullptr;
    int hold_left_ = 0;
};

}  // namespace strata::program
