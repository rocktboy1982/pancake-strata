// strata-q4-lite: two small host-testable decisions about the machine's limits (tests: q4_limits_test.cpp).
#pragma once
#include <algorithm>
#include <cstdint>

namespace strata::q4lite {

// The default RAM budget (bytes) of the elastic expert tier when --ram-budget-mib is not given.  Never 0 (0 means "no limit": a 13.9 GB laptop then
// pinned everything it could and ended with "pinned RAM ... out of memory").
//   RAM >  14 GiB : RAM - 10 GiB   (leave 10 GiB to the system, the PLE table's reads and the rest; unchanged since the first release: 16 GiB -> 6 GiB, 64 GiB -> 54 GiB)
//   RAM <= 14 GiB : clamp(RAM / 4, 1 GiB, 2 GiB)   (13.9 GiB -> 2 GiB, the value measured to run on a 13.9 GB laptop with 4.5 GB free; 8 GiB -> 2 GiB; 4 GiB -> 1 GiB)
// The experts beyond the budget stay in the model file (the SSD tier), so a small budget costs speed, not correctness.
inline uint64_t auto_ram_budget_bytes(uint64_t phys_bytes) {
    constexpr uint64_t GiB = 1ull << 30;
    if (phys_bytes > 14 * GiB) return phys_bytes - 10 * GiB;
    return std::min<uint64_t>(2 * GiB, std::max<uint64_t>(1 * GiB, phys_bytes / 4));
}

// Can the GDN chunk kernel (prefill/gdn_chunk.cu, dynamic shared memory `required_bytes`) launch on a device whose per-block opt-in maximum is
// `optin_max_bytes`?  An unknown limit (<= 0) keeps the chunk path (the previous behaviour).
inline bool gdn_chunk_smem_fits(int required_bytes, int optin_max_bytes) {
    return optin_max_bytes <= 0 || required_bytes <= optin_max_bytes;
}

}  // namespace strata::q4lite
