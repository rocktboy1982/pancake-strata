// STRATA_SNAPSHOT_PIN hooks of ConversationBuffer (LEADS.md Part Y Y1): with the hooks unset a buffer allocates as always; with them set every
// heap segment is pinned when allocated and unpinned when freed (by the same pointer and size), and the bytes are the same either way.  CPU only.
#include "strata/core/conversation_buffer.hpp"

#include <cstdio>
#include <cstring>
#include <map>
#include <vector>

using strata::core::ConversationBuffer;
namespace cbd = strata::core::conversation_buffer_detail;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

static std::map<void*, size_t> live;
static int pins = 0, unpins = 0;
static void on_pin(void* p, size_t n) { live[p] = n; ++pins; }
static void on_unpin(void* p, size_t n) noexcept {
    auto it = live.find(p);
    if (it != live.end() && it->second == n) live.erase(it);
    ++unpins;
}

static void fill_and_check(size_t n) {
    ConversationBuffer b;
    b.resize(n);
    b.visit(0, n, [&](uint8_t* p, size_t c, size_t at) {
        for (size_t i = 0; i < c; ++i) p[i] = (uint8_t) ((at + i) * 7 + 3);
        return true;
    });
    std::vector<uint8_t> out(n);
    CHECK(b.read(out.data(), 0, n));
    bool same = true;
    for (size_t i = 0; i < n; ++i) same = same && out[i] == (uint8_t) (i * 7 + 3);
    CHECK(same);
}

int main() {
    CHECK(cbd::segment_pin_hook().pin == nullptr && cbd::segment_pin_hook().unpin == nullptr);   // the default: no hook
    fill_and_check((size_t) 40 << 20);
    CHECK(pins == 0 && unpins == 0);
    cbd::segment_pin_hook().pin = &on_pin;
    cbd::segment_pin_hook().unpin = &on_unpin;
    const size_t n = ((size_t) 40 << 20) + 12345;   // two full 16 MiB segments and a tail
    fill_and_check(n);
    CHECK(pins >= 3);                  // every segment went through the hook
    CHECK(pins == unpins);             // and came back through it, with its own pointer and size
    CHECK(live.empty());
    {   // a buffer that is moved keeps its segments pinned until the last owner frees them
        ConversationBuffer a;
        a.resize((size_t) 20 << 20);
        const size_t held = live.size();
        ConversationBuffer b(std::move(a));
        CHECK(live.size() == held && held >= 2);
    }
    CHECK(live.empty());
    cbd::segment_pin_hook() = cbd::SegmentPinHook{};
    if (failed) { std::fprintf(stderr, "conversation_buffer_pin_test: %d failure(s)\n", failed); return 1; }
    std::printf("conversation_buffer_pin_test: ok\n");
    return 0;
}
