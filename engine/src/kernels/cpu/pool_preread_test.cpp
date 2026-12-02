// STRATA_POOL_PREREAD: the pool takes pre-read posts only when the switch is on, the parked workers claim every chunk of a
// post, a newer post replaces an older one, a real job (run_range) still runs and returns the same values while a post is
// queued, and the pool unregisters itself on destruction.  CPU only; read-only prefetch hints, so the check is on the
// bookkeeping and on bitwise-unchanged job results.
#include "strata/kernels/cpu/pool.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

namespace cpu = strata::kernels::cpu;

static void put_env(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}
static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)

static void sq(void* ctx, int i) { static_cast<long long*>(ctx)[i] = (long long) i * i + 3; }

static bool wait_claimed(const cpu::ExpertPool& p, uint32_t want, int ms) {
    const auto t0 = std::chrono::steady_clock::now();
    while (p.preread_claimed() < want) {
        if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(ms)) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

int main() {
    // the workers sleep after kSpinBeforeSleep (20 ms) and only a job wakes them: keep them spinning for the test (a post to a
    // sleeping pool waits for the next job, which is harmless in the engine: pre-reads are posted during a window's layers)
    put_env("STRATA_POOL_SPIN_US", "30000000");
    std::vector<uint8_t> a(300 * 1024, 1), b(300 * 1024, 2);   // two "blobs" of 300 KiB = 5 chunks of 64 KiB each
    const uint8_t* ptrs[2] = {a.data(), b.data()};
    {   // off (the default): nothing registered, a post is dropped
        put_env("STRATA_POOL_PREREAD", "0");
        cpu::ExpertPool pool(2, false, true);
        CHECK(!pool.preread_enabled());
        CHECK(cpu::ExpertPool::preread_pool() == nullptr);
        pool.post_preread(ptrs, 2, a.size());
        CHECK(pool.preread_posted() == 0);
    }
    {   // on: the first pool takes the posts, the second does not
        put_env("STRATA_POOL_PREREAD", "1");
        cpu::ExpertPool pool(2, false, true);
        cpu::ExpertPool other(1, false, true);
        CHECK(pool.preread_enabled());
        CHECK(!other.preread_enabled());
        CHECK(cpu::ExpertPool::preread_pool() == &pool);
        pool.post_preread(ptrs, 2, a.size());
        CHECK(pool.preread_posted() == 10);   // 2 blobs x 5 chunks
        CHECK(wait_claimed(pool, 10, 5000));   // the parked workers claim all of them
        pool.post_preread(ptrs, 1, 64 * 1024);   // a newer post replaces the old one
        CHECK(pool.preread_posted() == 1);
        CHECK(wait_claimed(pool, 1, 5000));
        pool.post_preread(ptrs, 0, 64 * 1024);   // an empty post changes nothing
        CHECK(pool.preread_posted() == 1);
        // a real job runs and returns the same values with a post queued
        pool.post_preread(ptrs, 2, a.size());
        std::vector<long long> out(64, 0);
        pool.run_range(64, sq, out.data());
        bool same = true;
        for (int i = 0; i < 64; ++i) same = same && out[(size_t) i] == (long long) i * i + 3;
        CHECK(same);
    }
    CHECK(cpu::ExpertPool::preread_pool() == nullptr);   // the pool unregistered itself
    put_env("STRATA_POOL_PREREAD", "0");
    if (g_fail == 0) std::printf("pool_preread_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
