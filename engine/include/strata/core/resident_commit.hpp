// STRATA_RESIDENT_COMMIT_THREADS=<n> (default 0 = off): the host memcpy commit of the resident RAM mode's adaptive swaps (an evicted
// expert's bytes from its exchange buffer into `in`'s place of the RAM copy: FileExpertSource::commit_exchanges / commit_copies) as ONE
// batched pass over the round's copies, split by bytes over up to n threads, instead of the one thread copying a 1.4-2 MB expert at a time
// (about 10 GB/s of one core against the 25+ GB/s the dual-channel DRAM gives several).  The round already commits in one call; what the
// batch changes is the wall time of that call.  The bytes moved, and where they land, are the serial loop's.
//
// Pure and header-only (tests/core/resident_dup_test.cpp: byte-identical to the serial loop for every thread count).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace strata::core {

struct CommitCopy {
    uint8_t* dst;
    const uint8_t* src;
    size_t bytes;
};

/// 0 (unset, 0, a mistyped value) = off; otherwise the thread count, capped at 16.
inline int resident_commit_threads(const char* v) {
    if (v == nullptr || v[0] == '\0') return 0;
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || n < 1) return 0;
    return (int) std::min<long>(n, 16);
}

/// The copies as `parts` consecutive pieces of nearly equal bytes: piece k is the half-open range [cut[k], cut[k+1]) of byte positions
/// over the concatenation of all copies, so a copy larger than a piece is split between threads (the copies do not overlap).
inline std::vector<size_t> commit_cuts(size_t total, int parts) {
    std::vector<size_t> cut((size_t) std::max(parts, 1) + 1, 0);
    for (size_t k = 0; k < cut.size(); ++k) cut[k] = total / (cut.size() - 1) * k + std::min(k, total % (cut.size() - 1));
    cut.back() = total;
    return cut;
}

/// Runs every copy.  threads <= 1, or less than 4 MiB in all (a thread costs more than it saves): in this thread, in order.
inline void run_commit_copies(const std::vector<CommitCopy>& copies, int threads) {
    size_t total = 0;
    for (const CommitCopy& c : copies) total += c.bytes;
    if (threads <= 1 || total < (size_t(4) << 20)) {
        for (const CommitCopy& c : copies) std::memcpy(c.dst, c.src, c.bytes);
        return;
    }
    const std::vector<size_t> cut = commit_cuts(total, threads);
    auto work = [&](size_t from, size_t to) {   // byte positions [from, to) of the concatenation
        size_t base = 0;
        for (const CommitCopy& c : copies) {
            const size_t lo = std::max(from, base), hi = std::min(to, base + c.bytes);
            if (lo < hi) std::memcpy(c.dst + (lo - base), c.src + (lo - base), hi - lo);
            base += c.bytes;
            if (base >= to) break;
        }
    };
    std::vector<std::thread> pool;
    for (size_t k = 1; k + 1 < cut.size(); ++k) pool.emplace_back(work, cut[k], cut[k + 1]);
    work(cut[0], cut[1]);
    for (auto& t : pool) t.join();
}

}  // namespace strata::core
