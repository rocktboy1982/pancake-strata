// src/prefill/prefill_expert_rank_test.cpp - X1 STRATA_PF_PREFETCH: the per-layer expert order the prefetch walks.
// Prefill::set_expert_rank turns the --expert-profile ranking ((layer, expert) pairs, most used first) into one list a layer:
// profile order first, a repeated pair and an out-of-range pair ignored, then every unranked expert in id order.  Host only, no GPU.
#include "strata/prefill/prefill.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); ++fails; }
}
}  // namespace

int main() {
    using strata::prefill::Prefill;
    check(Prefill::expert_rank(0).empty(), "unset: empty");
    // 2 layers, 6 experts: layer 0 ranks 4, 1, 4 (repeat), 9 (out of range), layer 1 ranks 5, 0; (7, 1) has a bad layer, (1, -1) a bad expert
    const std::vector<std::pair<int32_t, int32_t>> ranked = {{0, 4}, {1, 5}, {0, 1}, {0, 4}, {0, 9}, {7, 1}, {1, 0}, {1, -1}};
    Prefill::set_expert_rank(ranked, 2, 6);
    const std::vector<int32_t> want0 = {4, 1, 0, 2, 3, 5};
    const std::vector<int32_t> want1 = {5, 0, 1, 2, 3, 4};
    check(Prefill::expert_rank(0) == want0, "layer 0 order");
    check(Prefill::expert_rank(1) == want1, "layer 1 order");
    check(Prefill::expert_rank(2).empty(), "past the last layer: empty");
    check(Prefill::expert_rank(-1).empty(), "negative layer: empty");
    // a second call replaces the first
    Prefill::set_expert_rank({{1, 3}}, 2, 4);
    check(Prefill::expert_rank(0) == (std::vector<int32_t>{0, 1, 2, 3}), "second call, layer 0: all unranked, id order");
    check(Prefill::expert_rank(1) == (std::vector<int32_t>{3, 0, 1, 2}), "second call, layer 1");
    std::printf("prefill_expert_rank_test: %s\n", fails ? "FAILED" : "all checks passed");
    return fails ? 1 : 0;
}
