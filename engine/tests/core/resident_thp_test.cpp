// resident_thp.hpp (STRATA_RESIDENT_THP, LEADS.md Part X X10): the request rule of the resident RAM copy. CPU only.
#include "strata/core/resident_thp.hpp"

#include <cstdio>
#include <cstdlib>

using strata::core::ThpRequest;
using strata::core::resident_thp_request;

static int checks = 0;
static void check(bool ok, const char* what) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

int main() {
    const uint64_t GiB = 1ull << 30;
    const uint64_t big = 40 * GiB;
    // unset or not "1": off, whatever the machine looks like (the default path is the cudaHostAlloc copy)
    check(resident_thp_request(nullptr, nullptr, "madvise", false, false, 200 * GiB, big) == ThpRequest::Skip, "unset: skip");
    check(resident_thp_request("0", nullptr, "madvise", false, false, 200 * GiB, big) == ThpRequest::Skip, "0: skip");
    check(resident_thp_request("", nullptr, "always", false, false, 200 * GiB, big) == ThpRequest::Skip, "empty: skip");
    // on
    check(resident_thp_request("1", nullptr, "madvise", false, false, 200 * GiB, big) == ThpRequest::Madvise, "madvise mode, enough blocks");
    check(resident_thp_request("1", nullptr, "always", false, false, 0, big) == ThpRequest::Always, "always mode: no free-block check");
    check(resident_thp_request("1", nullptr, "never", false, false, 200 * GiB, big) == ThpRequest::Skip, "THP never: skip");
    check(resident_thp_request("1", nullptr, "", false, false, 200 * GiB, big) == ThpRequest::Skip, "THP unreadable: skip");
    // the arena's rules
    check(resident_thp_request("1", "1", "madvise", false, false, 200 * GiB, big) == ThpRequest::Skip, "STRATA_NO_ARENA_THP=1: skip");
    check(resident_thp_request("1", "1", "always", false, false, 200 * GiB, big) == ThpRequest::Skip, "STRATA_NO_ARENA_THP=1 also in always mode");
    check(resident_thp_request("1", nullptr, "madvise", true, false, 200 * GiB, big) == ThpRequest::Skip, "integrated gfx11 rule: skip");
    check(resident_thp_request("1", "0", "madvise", true, false, 200 * GiB, big) == ThpRequest::Madvise, "STRATA_NO_ARENA_THP=0 overrides the iGPU rule");
    check(resident_thp_request("1", nullptr, "madvise", false, false, big + GiB, big) == ThpRequest::Skip, "free blocks short of arena + 2 GiB: skip (#2126)");
    check(resident_thp_request("1", nullptr, "madvise", false, true, big + GiB, big) == ThpRequest::Madvise, "STRATA_ARENA_THP forces it");
    check(resident_thp_request("1", nullptr, "madvise", false, false, big + 2 * GiB, big) == ThpRequest::Madvise, "exactly arena + 2 GiB: ok");
    std::printf("resident_thp_test: %d checks passed\n", checks);
    return 0;
}
