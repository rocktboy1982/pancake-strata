// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/prefill/prefill_restore.hpp - STRATA_PREFILL_RESTORE (opt-in, default off; MOD_PLAN.md "Prefill regression hunt",
// TEST_LEDGER.md T-1030 / T-1190): the prompt-side switches of the old `updated` preset that the v0.2.23 stock preset does not set,
// as ONE switch for a discrete RDNA3 card (gfx1100 / gfx1101 / gfx1102).
//
// Why: on the 5950X / PCIe 4.0 box the `updated` preset (v0.2.16 + these switches) read a cold 64K prompt at 2,950-3,130 tok/s
// and a 100K prompt at 3,000-3,070 tok/s (T-1030, bench/results/2026-11-27-box-5950x-us17-rest/final); stock v0.2.23 and its
// consolidated build read 2,650 and 2,340-2,370.  Every switch below is code that v0.2.23 still has; the stock preset just does
// not set it.  Each one has its own screen arm (bench/specs/610-*.json): this bundle is a convenience for the box, never a
// verdict about one switch (AGENTS.md flag testing protocol 1).
//
//   STRATA_PREFILL_RESTORE=1   the set whose quality gate passed on the v0.2.16 line (T-1190 groups B3, B4, D2: staging depth,
//                              scratch and region layout, scorer row split, KV prefetch and host DMA), no change of the numbers
//                              intended: PREFILL_RING=192, PF_GROUP_SCRATCH=1, PF_HC_REGION=1, QSA_ROWS=1, KV_PREFETCH=1,
//                              KV_HOST_DMA=1
//   STRATA_PREFILL_RESTORE=2   level 1 plus the two that change rounding (gate: T-1029 G1 PASS for PF_HCDOWN, T-1190 B4 PASS for
//                              the prefill group with PROMPT_ATTN_IMMA): PROMPT_ATTN_IMMA=1, PF_HCDOWN=1
//
// A switch the user set (to anything, including 0) is never overridden.  Unset, empty or 0: nothing happens and the engine runs
// exactly the code it ran before.  Not part of the table: STAGER_RING (its own default is 4 x the pool threads on a file source, a
// fixed 64 can be smaller), PF_F16 (v0.2.23's value 2 is the faster one, T-1204), GPU_MAX_HW_QUEUES (T-1028: no benefit).
#pragma once

#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "strata/kernels/gfx_arch.hpp"

namespace strata::prefill {

/// The level in STRATA_PREFILL_RESTORE: 0 (unset, empty, 0 or not a number), 1, or 2 (2 and anything above it).
inline int prefill_restore_level(const char* v) noexcept {
    if (v == nullptr || v[0] < '0' || v[0] > '9') return 0;
    const int n = std::atoi(v);
    return n <= 0 ? 0 : (n >= 2 ? 2 : 1);
}

/// The switches of `level` for `gcn_arch`, in the order they are set; empty at level 0 and on every card but a discrete RDNA3.
inline std::vector<std::pair<std::string, std::string>> prefill_restore_env(const char* gcn_arch, int level) {
    std::vector<std::pair<std::string, std::string>> t;
    if (level <= 0 || gcn_arch == nullptr || !strata::kernels::gfx_arch_is_discrete_rdna3(gcn_arch)) return t;
    t = {
        {"STRATA_PREFILL_RING", "192"},
        {"STRATA_PF_GROUP_SCRATCH", "1"},
        {"STRATA_PF_HC_REGION", "1"},
        {"STRATA_QSA_ROWS", "1"},
        {"STRATA_KV_PREFETCH", "1"},
        {"STRATA_KV_HOST_DMA", "1"},
    };
    if (level >= 2) {
        t.push_back({"STRATA_PROMPT_ATTN_IMMA", "1"});
        t.push_back({"STRATA_PF_HCDOWN", "1"});
    }
    return t;
}

}  // namespace strata::prefill
