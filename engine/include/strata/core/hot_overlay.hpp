// include/strata/core/hot_overlay.hpp - LEADS.md S15, STRATA_HOT_OVERLAY (default off, LOSSY lane, quality-raising): the host rules of
// a "hot expert overlay": a small set of the most routed (layer, expert) pairs served from a higher-precision copy than the pack holds.
//
// WHAT IS CODED (host only, header-only, tests in src/core/hot_overlay_test.cpp): the HOV1 manifest (strict parser), the byte math of an
// expert blob in the types an overlay may use, the selection of the hot set from routing counts (per layer top-k, or a global byte
// budget), and the plan (extra bytes, arena slots displaced).  The offline builder is tools/pancake/hot_overlay.py (same selection, same
// bytes, same HOV1 writer; a test pins the two together on a golden vector).
//
// WHAT IS NOT CODED: SERVING.  The engine only validates the file and prints the plan at start-up (verify.cpp); no decode path reads an
// overlay blob.  Design of the serving half, from the code (not run): the grouped expert kernels take ONE layout per call
// (native_expert_layout(gu_type, d_type, n_embd, n_ff), iq_kernels.hpp), so a hot expert is served by a SECOND grouped call of the same
// layer with the overlay layout and the overlay blobs, the entries of the window being partitioned hot / not hot on the host; no new
// device code is needed when the overlay types are among the ones the kernels already take (i8_expert.cuh i8_gu_type: Q8_0 8, Q4_K 12,
// Q5_K 13, Q6_K 14, Q2_0 42, IQ4_XS 23 ...; i8_d_type: Q5_0 6, Q5_1 7, Q8_0 8, Q2_0 42, IQ4_NL 20).  F16 / BF16 are NOT among them: a bf16
// overlay (the Flash-Next recipe's choice) needs a new kernel.  n_ff = 640 is not a multiple of 256, so a K-quant DOWN projection is
// impossible on this shape (row bytes 0 below): the down types are the 32-value ones.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

/// ggml type -> (values per block, bytes per block) for the types an overlay (or the base pack) may name.  False: not listed.
/// 42 is this fork's Q2_0 (2.25 bits per value: 64 values in 18 bytes; i8_block_vals(42) == 64).
inline bool hot_type_info(int t, int& vals, int& bytes) {
    switch (t) {
        case 1:  vals = 1;   bytes = 2;   return true;   // F16
        case 30: vals = 1;   bytes = 2;   return true;   // BF16
        case 2:  vals = 32;  bytes = 18;  return true;   // Q4_0
        case 6:  vals = 32;  bytes = 22;  return true;   // Q5_0
        case 7:  vals = 32;  bytes = 24;  return true;   // Q5_1
        case 8:  vals = 32;  bytes = 34;  return true;   // Q8_0
        case 12: vals = 256; bytes = 144; return true;   // Q4_K
        case 13: vals = 256; bytes = 176; return true;   // Q5_K
        case 14: vals = 256; bytes = 210; return true;   // Q6_K
        case 17: vals = 256; bytes = 74;  return true;   // IQ2_XS
        case 20: vals = 32;  bytes = 18;  return true;   // IQ4_NL
        case 21: vals = 256; bytes = 110; return true;   // IQ3_S
        case 23: vals = 256; bytes = 136; return true;   // IQ4_XS
        case 42: vals = 64;  bytes = 18;  return true;   // Q2_0
        default: return false;
    }
}

/// Bytes of one row of `n` values; 0 when the type is unknown or `n` is not a whole number of blocks.
inline int64_t hot_row_bytes(int type, int64_t n) {
    int vals = 0, bytes = 0;
    if (!hot_type_info(type, vals, bytes) || n <= 0 || n % vals != 0) return 0;
    return n / vals * bytes;
}

/// One expert blob = gate rows [n_ff x n_embd], up rows [n_ff x n_embd] (type gu), down rows [n_embd x n_ff] (type d), in that order.
/// 0 when a row size is 0.  Q2_0 everywhere on Flash-Next (2560 / 640): 2 * 640 * 720 + 2560 * 180 = 1,382,400.
inline int64_t hot_blob_bytes(int gu, int d, int64_t n_embd, int64_t n_ff) {
    const int64_t g = hot_row_bytes(gu, n_embd), dn = hot_row_bytes(d, n_ff);
    return g > 0 && dn > 0 ? 2 * n_ff * g + n_embd * dn : 0;
}

inline constexpr uint32_t kHotHeaderBytes = 32;
inline constexpr uint32_t kHotEntryBytes = 24;
inline constexpr uint32_t kHotMaxEntries = 1u << 20;

struct HotEntry {
    uint16_t layer = 0, expert = 0;
    int32_t gu_type = 0, d_type = 0;
    uint32_t bytes = 0;      ///< the blob's size, = hot_blob_bytes(gu_type, d_type, n_embd, n_ff)
    uint64_t offset = 0;     ///< absolute offset of the blob in the file
};

struct HotManifest {
    uint32_t n_layers = 0, n_expert = 0, n_embd = 0, n_ff = 0;
    uint32_t base_blob = 0;  ///< the bytes of the base expert blob an entry replaces (0 = the builder did not know)
    std::vector<HotEntry> entries;   ///< strictly ascending by (layer, expert)
};

namespace hot_detail {
inline uint32_t rd32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint64_t rd64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
inline uint16_t rd16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline bool fail(std::string& err, const std::string& m) { err = m; return false; }
}  // namespace hot_detail

/// HOV1 (little endian): "HOV1", u32 version = 1, u32 n_layers, u32 n_expert, u32 n_embd, u32 n_ff, u32 n_entries, u32 base_blob; then
/// n_entries x { u16 layer, u16 expert, i32 gu_type, i32 d_type, u32 bytes, u64 offset } (24 bytes), ascending by (layer, expert); then the
/// blobs at their offsets (>= the end of the table, 64-byte aligned, inside the file, not overlapping).
/// `p` holds the first `avail` bytes of the file (at least the header and the table), `file_size` is the whole file's size.
/// Every refusal names its reason; nothing is allocated beyond the entry table, which is bounded by kHotMaxEntries and by `avail`.
inline bool hot_manifest_parse(const uint8_t* p, uint64_t avail, uint64_t file_size, HotManifest& m, std::string& err) {
    using namespace hot_detail;
    m = HotManifest{};
    if (avail < kHotHeaderBytes) return fail(err, "shorter than the 32-byte header");
    if (std::memcmp(p, "HOV1", 4) != 0) return fail(err, "not a HOV1 file");
    if (rd32(p + 4) != 1) return fail(err, "unknown HOV1 version");
    m.n_layers = rd32(p + 8); m.n_expert = rd32(p + 12); m.n_embd = rd32(p + 16); m.n_ff = rd32(p + 20);
    const uint32_t n = rd32(p + 24);
    m.base_blob = rd32(p + 28);
    if (m.n_layers == 0 || m.n_layers > 4096 || m.n_expert == 0 || m.n_expert > 65536 || m.n_embd == 0 || m.n_ff == 0 || m.n_embd > (1u << 20) || m.n_ff > (1u << 20))
        return fail(err, "geometry out of range");
    if (n > kHotMaxEntries || (uint64_t) n > (uint64_t) m.n_layers * m.n_expert) return fail(err, "entry count out of range");
    const uint64_t table_end = (uint64_t) kHotHeaderBytes + (uint64_t) n * kHotEntryBytes;
    if (avail < table_end || file_size < table_end) return fail(err, "the entry table is cut short");
    m.entries.resize(n);
    int64_t prev = -1;
    for (uint32_t i = 0; i < n; ++i) {
        const uint8_t* q = p + kHotHeaderBytes + (uint64_t) i * kHotEntryBytes;
        HotEntry& e = m.entries[i];
        e.layer = rd16(q); e.expert = rd16(q + 2);
        e.gu_type = (int32_t) rd32(q + 4); e.d_type = (int32_t) rd32(q + 8);
        e.bytes = rd32(q + 12); e.offset = rd64(q + 16);
        if (e.layer >= m.n_layers || e.expert >= m.n_expert) return fail(err, "entry " + std::to_string(i) + ": layer or expert out of range");
        const int64_t key = (int64_t) e.layer * (int64_t) m.n_expert + e.expert;
        if (key <= prev) return fail(err, "entry " + std::to_string(i) + ": not strictly ascending by (layer, expert)");
        prev = key;
        const int64_t want = hot_blob_bytes(e.gu_type, e.d_type, m.n_embd, m.n_ff);
        if (want <= 0) return fail(err, "entry " + std::to_string(i) + ": type pair " + std::to_string(e.gu_type) + "/" + std::to_string(e.d_type) + " does not fit the geometry");
        if ((int64_t) e.bytes != want) return fail(err, "entry " + std::to_string(i) + ": blob bytes disagree with its types");
        if (e.offset < table_end || e.offset % 64 != 0 || e.offset > file_size || (uint64_t) e.bytes > file_size - e.offset)
            return fail(err, "entry " + std::to_string(i) + ": blob outside the file, before the table or unaligned");
    }
    std::vector<std::pair<uint64_t, uint64_t>> iv;   // overlap check on a copy sorted by offset
    iv.reserve(n);
    for (const HotEntry& e : m.entries) iv.emplace_back(e.offset, e.offset + e.bytes);
    std::sort(iv.begin(), iv.end());
    for (size_t i = 1; i < iv.size(); ++i)
        if (iv[i].first < iv[i - 1].second) return fail(err, "two blobs overlap");
    return true;
}

/// Reads the header and the table of `path` (not the blobs) and validates them.  False with `err`.
inline bool hot_manifest_load(const char* path, HotManifest& m, std::string& err) {
    std::FILE* f = std::fopen(path, "rb");
    if (f == nullptr) return hot_detail::fail(err, std::string("cannot open ") + path);
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz < 0) { std::fclose(f); return hot_detail::fail(err, "cannot size the file"); }
    uint8_t head[kHotHeaderBytes];
    if (std::fread(head, 1, sizeof head, f) != sizeof head) { std::fclose(f); return hot_detail::fail(err, "shorter than the 32-byte header"); }
    uint64_t want = kHotHeaderBytes;
    if (std::memcmp(head, "HOV1", 4) == 0) {
        const uint32_t n = hot_detail::rd32(head + 24);
        want += (uint64_t) std::min<uint32_t>(n, kHotMaxEntries) * kHotEntryBytes;   // a larger n is refused by the parser
    }
    want = std::min<uint64_t>(want, (uint64_t) sz);
    std::vector<uint8_t> buf((size_t) want);
    std::memcpy(buf.data(), head, std::min<uint64_t>(want, sizeof head));
    if (want > sizeof head && std::fread(buf.data() + sizeof head, 1, (size_t) (want - sizeof head), f) != (size_t) (want - sizeof head)) {
        std::fclose(f);
        return hot_detail::fail(err, "the entry table is cut short");
    }
    std::fclose(f);
    return hot_manifest_parse(buf.data(), want, (uint64_t) sz, m, err);
}

/// The hot set from routing counts [n_layers x n_expert]: the k most counted experts of EVERY layer (ties: the lower expert index; an
/// expert never routed is not taken).  Ascending by (layer, expert).  Same rule as tools/pancake/hot_overlay.py select_per_layer.
inline std::vector<std::pair<int, int>> hot_select_per_layer(const std::vector<uint64_t>& counts, int n_layers, int n_expert, int k) {
    std::vector<std::pair<int, int>> out;
    if (n_layers <= 0 || n_expert <= 0 || k <= 0 || counts.size() < (size_t) n_layers * (size_t) n_expert) return out;
    std::vector<int> idx((size_t) n_expert);
    for (int l = 0; l < n_layers; ++l) {
        const uint64_t* c = counts.data() + (size_t) l * (size_t) n_expert;
        for (int e = 0; e < n_expert; ++e) idx[(size_t) e] = e;
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return c[a] > c[b]; });   // stable: equal counts keep ascending index
        std::vector<int> take;
        for (int i = 0; i < n_expert && (int) take.size() < k; ++i)
            if (c[idx[(size_t) i]] > 0) take.push_back(idx[(size_t) i]);
        std::sort(take.begin(), take.end());
        for (int e : take) out.emplace_back(l, e);
    }
    return out;
}

/// The hot set under a byte budget: experts of all layers by count, most first (ties: lower layer, then lower expert), each costing
/// `extra_per_expert` bytes over its base blob, until the budget is spent.  Ascending by (layer, expert).
inline std::vector<std::pair<int, int>> hot_select_budget(const std::vector<uint64_t>& counts, int n_layers, int n_expert,
                                                          uint64_t extra_per_expert, uint64_t budget_bytes) {
    std::vector<std::pair<int, int>> out;
    if (n_layers <= 0 || n_expert <= 0 || extra_per_expert == 0 || counts.size() < (size_t) n_layers * (size_t) n_expert) return out;
    std::vector<int> idx((size_t) n_layers * (size_t) n_expert);
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int) i;
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return counts[(size_t) a] > counts[(size_t) b]; });
    const uint64_t max_n = budget_bytes / extra_per_expert;
    for (size_t i = 0; i < idx.size() && out.size() < max_n; ++i) {
        if (counts[(size_t) idx[i]] == 0) break;
        out.emplace_back(idx[i] / n_expert, idx[i] % n_expert);
    }
    std::sort(out.begin(), out.end());
    return out;
}

struct HotPlan {
    uint64_t entries = 0;
    uint64_t overlay_bytes = 0;      ///< sum of the overlay blobs (host RAM the file occupies when mapped)
    int64_t extra_bytes = 0;         ///< overlay bytes minus the base blobs they replace (VRAM the hot experts need beyond their own slots)
    int64_t slots_displaced = 0;     ///< extra_bytes / slot stride, rounded up: arena slots that no longer hold a base expert (0 when unknown)
};

/// `base_blob`: the base blob bytes per expert (the manifest's own field when 0 is passed); `slot_stride`: the arena slot bytes (0 = unknown).
inline HotPlan hot_plan(const HotManifest& m, int64_t base_blob, int64_t slot_stride) {
    HotPlan p;
    if (base_blob <= 0) base_blob = (int64_t) m.base_blob;
    p.entries = m.entries.size();
    for (const HotEntry& e : m.entries) p.overlay_bytes += e.bytes;
    p.extra_bytes = (int64_t) p.overlay_bytes - (int64_t) p.entries * base_blob;
    if (base_blob > 0 && slot_stride > 0 && p.extra_bytes > 0) p.slots_displaced = (p.extra_bytes + slot_stride - 1) / slot_stride;
    return p;
}

/// The start-up line of STRATA_HOT_OVERLAY (engine glue calls this once).  True: `line` is the "on" text; false: `line` says why it is off.
inline bool hot_overlay_startup(const char* path, int64_t n_layers, int64_t n_expert, int64_t n_embd, int64_t n_ff, std::string& line) {
    HotManifest m;
    std::string err;
    if (!hot_manifest_load(path, m, err)) { line = std::string("STRATA_HOT_OVERLAY=") + path + ": " + err + " (switch off)"; return false; }
    if ((int64_t) m.n_layers != n_layers || (int64_t) m.n_expert != n_expert || (int64_t) m.n_embd != n_embd || (int64_t) m.n_ff != n_ff) {
        line = std::string("STRATA_HOT_OVERLAY=") + path + ": built for another geometry (" + std::to_string(m.n_layers) + " layers x " +
               std::to_string(m.n_expert) + " experts, " + std::to_string(m.n_embd) + " x " + std::to_string(m.n_ff) + ") (switch off)";
        return false;
    }
    const HotPlan p = hot_plan(m, 0, 0);
    char b[512];
    std::snprintf(b, sizeof b,
                  "STRATA_HOT_OVERLAY=%s (LOSSY: changes the output, raises quality; gates required): %llu hot experts, overlay %.1f MiB, %+.1f MiB over the "
                  "base blobs; RESERVED: serving is NOT wired, no decode path reads the overlay (plan check only)",
                  path, (unsigned long long) p.entries, (double) p.overlay_bytes / 1048576.0, (double) p.extra_bytes / 1048576.0);
    line = b;
    return true;
}

}  // namespace strata::core
