// STRATA_RESIDENT_THP=1 (default off): the resident RAM copy of the experts (FileExpertSource::pin_cache_complement) is a 2 MiB
// aligned posix_memalign block, asked for transparent huge pages and registered with the driver, instead of a cudaHostAlloc block
// (4 KiB pages: every 3 MB expert read by the CPU pool costs about 750 TLB misses).  LEADS.md Part X X10 (ElXreno 2ec8d23b87, MIT);
// the request rule is the expert arena's own (arch_defaults.hpp: STRATA_NO_ARENA_THP, THP "always", #2126's free-block check,
// STRATA_ARENA_THP=1 forces).  Pure, header-only: tests/core/resident_thp_test.cpp.
#pragma once

#include "strata/core/arch_defaults.hpp"

#include <cstdint>
#include <cstring>

namespace strata::core {

enum class ThpRequest { Skip, Always, Madvise };

/// `switch_env`: STRATA_RESIDENT_THP (nullptr = unset; only "1" turns it on).  `no_arena_thp`: STRATA_NO_ARENA_THP.  `thp_mode`: the
/// text in brackets of /sys/kernel/mm/transparent_hugepage/enabled ("always", "madvise", "never", "" when unreadable).  `igpu_rule`:
/// arena_no_thp_flag().  `force`: STRATA_ARENA_THP is set.  `free_huge`: bytes in free 2 MiB blocks.
///   Skip: switch off, the user or the device rule says no, THP is "never", or too few free blocks.
///   Always: the kernel backs the aligned block with huge pages itself (no madvise).  Madvise: MADV_HUGEPAGE is called.
inline ThpRequest resident_thp_request(const char* switch_env, const char* no_arena_thp, const char* thp_mode, bool igpu_rule,
                                       bool force, uint64_t free_huge, uint64_t bytes) {
    if (switch_env == nullptr || switch_env[0] != '1') return ThpRequest::Skip;
    const bool always = thp_mode != nullptr && std::strcmp(thp_mode, "always") == 0;
    const bool madvise_mode = thp_mode != nullptr && std::strcmp(thp_mode, "madvise") == 0;
    if (no_arena_thp != nullptr && no_arena_thp[0] != '0') return ThpRequest::Skip;   // the user's own "no"
    if (no_arena_thp == nullptr && igpu_rule) return ThpRequest::Skip;                 // an integrated gfx11 GPU: huge-page moves reset it
    if (always) return ThpRequest::Always;
    if (!madvise_mode) return ThpRequest::Skip;
    if (!force && strata::core::arena_thp_blocks_short(free_huge, bytes)) return ThpRequest::Skip;
    return ThpRequest::Madvise;
}

}  // namespace strata::core
