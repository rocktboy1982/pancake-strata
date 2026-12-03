// engine/src/inkling2/hip/ink_hip_port1.h
// Pure host/device logic of the ink-port1 switches (no HIP calls, no globals): host unit test tests/core/ink_hip_port1_test.cpp.
//
//   STRATA_INK_SYNC_H2D=1      synchronous copies for the tiny pageable batch descriptors (default off)
//   STRATA_INK_DEC_SPLITS=N    N KV splits (8, 16 or 32; 4 = shipped) for the one-token decode attention of the GLOBAL visits (default off)
//   STRATA_INK_DEC_SPLITS_MIN_CTX=P   the split count applies from position P on (default 8192)
//   STRATA_INK_GFX11_FAST=1    the Strix Halo "fast set" (fused SWA prefill attention, fused loop controllers, chunk 2048) on gfx1100..gfx1103
//
// Idea from the community forks: tsampazk/Strata 0a4f4c609 (sync H2D), maakiopus/Strata 25184b85a + pengin0503/Strata 085f72582 (decode splits),
// pengin0503/Strata 83d04b4e3 (gfx1101 gate).  Forks share the upstream licence; the LICENSE of each fork was not opened.
#pragma once

#include <cstdint>
#include <cstring>

namespace strata::inkling2::port1 {

// "1" switches a flag on; unset, empty, or anything else leaves it off.
inline bool flag_on(const char* v) noexcept { return v != nullptr && v[0] == '1' && v[1] == '\0'; }

// ---- decode attention splits -------------------------------------------------------------------------------------------------------------
inline constexpr int kDecSplitsBase = 4;            // the shipped split count of k3_flash_splitkv_part / _reduce
inline constexpr int kDecSplitsMinCtxDefault = 8192;
inline constexpr int kDecSplitsMax = 32;            // the partials buffer is sized for this many splits per head

// STRATA_INK_DEC_SPLITS value -> split count: 8, 16 and 32 are taken, everything else (unset, 0, 4, 5, -3, text) is the shipped 4.
inline int dec_splits_parse(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return kDecSplitsBase;
    int n = 0;
    for (const char* p = v; *p; ++p) {
        if (*p < '0' || *p > '9' || n > 1000) return kDecSplitsBase;
        n = n * 10 + (*p - '0');
    }
    return (n == 8 || n == 16 || n == 32) ? n : kDecSplitsBase;
}

inline int dec_splits_min_ctx_parse(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return kDecSplitsMinCtxDefault;
    int n = 0;
    for (const char* p = v; *p; ++p) {
        if (*p < '0' || *p > '9' || n > 100000000) return kDecSplitsMinCtxDefault;
        n = n * 10 + (*p - '0');
    }
    return n;
}

// Splits used by ONE row: a function of the row's own position only (never of the batch), so a row walks its keys the same way in a
// decode step and in a verify batch.  A sliding-window visit (swa_window > 0) always keeps the shipped 4.
constexpr int dec_splits_eff(int n_cfg, int swa_window, int cur_pos, int min_ctx) noexcept {
    return (n_cfg > kDecSplitsBase && swa_window <= 0 && cur_pos >= min_ctx) ? n_cfg : kDecSplitsBase;
}

// The key range [beg, end) of split `sp` of `n` splits for a row at position cur_pos (the shipped formula of k3_flash_splitkv_part).
struct SplitRange { int beg; int end; };
constexpr SplitRange dec_split_range(int n, int sp, int swa_window, int cur_pos) noexcept {
    const int k_start = (swa_window > 0 && cur_pos >= swa_window) ? (cur_pos - swa_window + 1) : 0;
    const int total = cur_pos - k_start + 1;
    const int chunk = (total + n - 1) / n;
    const int beg = k_start + sp * chunk;
    const int e = beg + chunk;
    return SplitRange{beg, (cur_pos + 1 < e) ? (cur_pos + 1) : e};
}

// ---- gfx11 fast set gate -------------------------------------------------------------------------------------------------------------------
// The device architectures the Strix Halo fast set is enabled on by STRATA_INK_GFX11_FAST=1.  `arch` is hipDeviceProp_t::gcnArchName
// ("gfx1100", or "gfx1100:sramecc-:xnack-" with feature suffixes).  gfx1103 is always an iGPU (780M / 760M), the others are discrete cards.
inline bool gfx11_fast_arch(const char* arch) noexcept {
    if (arch == nullptr) return false;
    static constexpr const char* kArch[] = {"gfx1100", "gfx1101", "gfx1102", "gfx1103"};
    for (const char* a : kArch) {
        const size_t n = std::strlen(a);
        if (std::strncmp(arch, a, n) == 0 && (arch[n] == '\0' || arch[n] == ':')) return true;
    }
    return false;
}

// env_on: STRATA_INK_GFX11_FAST is "1".  ep2: two-GPU expert split (never specialised).  integrated: hipDeviceProp_t::integrated.
inline bool gfx11_fast_applies(const char* arch, bool integrated, bool ep2, bool env_on) noexcept {
    if (!env_on || ep2 || !gfx11_fast_arch(arch)) return false;
    const bool is_1103 = std::strncmp(arch, "gfx1103", 7) == 0;
    return is_1103 || !integrated;
}

// chunk: STRATA_INK_GFX11_CHUNK text -> rows per prefill step (2048 default; 64..16384 else the default).
inline int gfx11_fast_chunk(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return 2048;
    int n = 0;
    for (const char* p = v; *p; ++p) {
        if (*p < '0' || *p > '9' || n > 100000) return 2048;
        n = n * 10 + (*p - '0');
    }
    return (n >= 64 && n <= 16384) ? n : 2048;
}

}  // namespace strata::inkling2::port1
