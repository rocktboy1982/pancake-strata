// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/core/oldarm_restore.hpp - STRATA_OLDARM_RESTORE (opt-in, default off; MOD_PLAN.md "Old wins hunt", TEST_LEDGER.md
// T-1870 / T-1030 / T-1190): the keys of the old `updated` arm (v0.2.16 + the fork's 56 env keys, configs/pancake/
// flashnext-iq2_xs-updated-hip.json) that neither the v0.2.23 stock preset, the gfx11 defaults nor STRATA_PREFILL_RESTORE set, and
// that v0.2.23 still reads, as ONE switch for a discrete RDNA3 card (gfx1100 / gfx1101 / gfx1102).  Bundle = convenience for one
// screen, never a verdict about one key (AGENTS.md flag testing protocol 1).
//
//   STRATA_OLDARM_RESTORE=1  keys whose quality gate group PASSED alone on the v0.2.16 line (T-1190): EXCHANGE_ROTATE (D1),
//                            VERIFY_QDEDUP (C3), FUSE_CONVAB (B5)
//   STRATA_OLDARM_RESTORE=2  level 1 plus GDN_CHUNKED (B5 PASS; upstream keeps it opt-in on gfx11 for the 4K+ KL bound), the old
//                            CPU prompt share (PREFILL_CPU_SHARE=0.6, _MAX=4096; B4 PASS), STAGER_RING=64 (C1 PASS; PREFILL_RESTORE
//                            leaves it out because v0.2.23's own default is 4 x pool threads) and ADAPT_OVERLAP (in the one group
//                            that failed, D2; the guilty key was POOL_FUSE_PHASES, T-1195, ADAPT_OVERLAP alone was never run)
//
// Left out on purpose (each with its reason, TEST_LEDGER.md T-1870): ATTN_DAILY (daily_attn() is `return false` on HIP in v0.2.23 and
// was in v0.2.16: the key did nothing on this card), POOL_FUSE_PHASES (GATED, T-1197), PF_F16=1 / GDN_PP=1 (v0.2.23's own values are
// the faster ones, T-1204), HC_Q8=0 / SH_STREAM=0 / ROUTE_TAIL_SKIP=0 / ENGINE_NICE=0 (explicit zeros, already v0.2.23's behaviour),
// GR_RDNA_Q8 / GR_RDNA_A8 / GR_INJ_UP (kernels not in v0.2.23: needs a hand port), GPU_MAX_HW_QUEUES (T-1028: no benefit), and the
// keys STRATA_PREFILL_RESTORE already sets.
//
// A switch the user set (to anything, including 0) is never overridden.  Unset, empty or 0: nothing happens.
#pragma once

#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "strata/kernels/gfx_arch.hpp"

namespace strata::core {

/// The level in STRATA_OLDARM_RESTORE: 0 (unset, empty, 0 or not a number), 1, or 2 (2 and anything above it).
inline int oldarm_restore_level(const char* v) noexcept {
    if (v == nullptr || v[0] < '0' || v[0] > '9') return 0;
    const int n = std::atoi(v);
    return n <= 0 ? 0 : (n >= 2 ? 2 : 1);
}

/// The switches of `level` for `gcn_arch`, in the order they are set; empty at level 0 and on every card but a discrete RDNA3.
inline std::vector<std::pair<std::string, std::string>> oldarm_restore_env(const char* gcn_arch, int level) {
    std::vector<std::pair<std::string, std::string>> t;
    if (level <= 0 || gcn_arch == nullptr || !strata::kernels::gfx_arch_is_discrete_rdna3(gcn_arch)) return t;
    t = {
        {"STRATA_EXCHANGE_ROTATE", "1"},
        {"STRATA_VERIFY_QDEDUP", "1"},
        {"STRATA_FUSE_CONVAB", "1"},
    };
    if (level >= 2) {
        t.push_back({"STRATA_GDN_CHUNKED", "1"});
        t.push_back({"STRATA_PREFILL_CPU_SHARE", "0.6"});
        t.push_back({"STRATA_PREFILL_CPU_SHARE_MAX", "4096"});
        t.push_back({"STRATA_STAGER_RING", "64"});
        t.push_back({"STRATA_ADAPT_OVERLAP", "1"});
    }
    return t;
}

}  // namespace strata::core
