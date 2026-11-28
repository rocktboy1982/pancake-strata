// include/strata/core/cu_mask.hpp - STRATA_AUX_CU_RESERVE=<n> / STRATA_AUX_CU_MASK=<hex> (default off; LEADS.md Part T T17).
// HIP only: CU masks for the verify path's streams (hipExtStreamCreateWithCUMask).  A masked stream gets hardware queues of its own, so
// an auxiliary stream (the copy stream, the wait-flag kernels, the shared-expert stream) never waits for a CU that the main stream holds.
//   STRATA_AUX_CU_RESERVE=n : the MAIN window stream is created without the lowest n CUs; the aux streams stay unmasked, so n CUs are
//                             free of window work for them.  n is clamped to [0, total - 1].  Costs n / total of the main ALU time.
//   STRATA_AUX_CU_MASK=hex  : the aux streams (copy, shared expert) are confined to these CUs (bit 0 = CU 0, little-endian words).
// Unset, empty, "0" or unparsable: no mask is built and every stream is created as before (byte-identical default).
// Plain arithmetic on a word vector: host-testable (engine/tests/core/cu_mask_test.cpp), no GPU needed.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::core::cu_mask {

/// Parse a hex string ("0x" optional, any length) into little-endian 32-bit words (word 0 = CUs 0..31).  False for empty, a non-hex
/// character, or an all-zero mask (a stream with no CU could never run).
inline bool parse_hex(const char* s, std::vector<uint32_t>& out) {
    out.clear();
    if (s == nullptr) return false;
    if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s += 2;
    const size_t n = std::strlen(s);
    if (n == 0) return false;
    const size_t words = (n + 7) / 8;
    out.assign(words, 0u);
    bool any = false;
    for (size_t i = 0; i < n; ++i) {
        const char c = s[n - 1 - i];   // the last character is the lowest nibble
        uint32_t v;
        if (c >= '0' && c <= '9') v = (uint32_t) (c - '0');
        else if (c >= 'a' && c <= 'f') v = (uint32_t) (c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v = (uint32_t) (c - 'A' + 10);
        else { out.clear(); return false; }
        out[i / 8] |= v << (4 * (i % 8));
        any = any || v != 0;
    }
    if (!any) { out.clear(); return false; }
    return true;
}

/// The mask of the main stream: every CU of [0, total) except the lowest `reserve`.  Empty when reserve <= 0 or total <= 1.
inline std::vector<uint32_t> main_mask(int total, int reserve) {
    std::vector<uint32_t> m;
    if (reserve <= 0 || total <= 1) return m;
    if (reserve > total - 1) reserve = total - 1;
    m.assign((size_t) (total + 31) / 32, 0u);
    for (int cu = reserve; cu < total; ++cu) m[(size_t) cu / 32] |= 1u << (cu % 32);
    return m;
}

/// Number of set bits.
inline int popcount(const std::vector<uint32_t>& m) {
    int n = 0;
    for (uint32_t w : m) for (; w; w &= w - 1) ++n;
    return n;
}

/// STRATA_AUX_CU_RESERVE: 0 when unset / not a positive number.
inline int reserve_env() {
    const char* e = std::getenv("STRATA_AUX_CU_RESERVE");
    if (e == nullptr || e[0] == 0) return 0;
    const int v = std::atoi(e);
    return v > 0 ? v : 0;
}

/// STRATA_AUX_CU_MASK: empty when unset or invalid.
inline std::vector<uint32_t> aux_mask_env() {
    std::vector<uint32_t> m;
    parse_hex(std::getenv("STRATA_AUX_CU_MASK"), m);
    return m;
}

}  // namespace strata::core::cu_mask
