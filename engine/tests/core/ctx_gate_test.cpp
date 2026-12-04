// include/strata/core/ctx_gate.hpp: the context-length gate of the stack's members.  No GPU.
//   1. ctx_gate_on: max <= 0 is always on (the default), else off from ctx >= max
//   2. parse: plain numbers, k suffix, unset/empty = -1, junk = -2
//   3. resolve: own value wins (also 0 = never gated), else the global, junk and unset = no gate
//   4. env-driven thresholds per member (read once; set before the first call), banner text, counters
#include <cstdio>
#include <cstdlib>
#include <string>

#include "strata/core/ctx_gate.hpp"

using namespace strata::core;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

static void set_env(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v == nullptr ? "" : v);
#else
    if (v == nullptr) unsetenv(k); else setenv(k, v, 1);
#endif
}

int main() {
    // 1. the rule
    CHECK(ctx_gate_on(0, 0) && ctx_gate_on(1000000, 0) && ctx_gate_on(1000000, -5));
    CHECK(ctx_gate_on(49151, 49152) && !ctx_gate_on(49152, 49152) && !ctx_gate_on(65536, 49152));
    CHECK(ctx_gate_on(0, 1));
    // 2. parse
    CHECK(ctx_gate_parse(nullptr) == -1 && ctx_gate_parse("") == -1);
    CHECK(ctx_gate_parse("49152") == 49152 && ctx_gate_parse("48k") == 49152 && ctx_gate_parse("48K") == 49152);
    CHECK(ctx_gate_parse("0") == 0);
    CHECK(ctx_gate_parse("x") == -2 && ctx_gate_parse("-3") == -2 && ctx_gate_parse("12kb") == -2 && ctx_gate_parse("1.5") == -2);
    // 3. resolve
    CHECK(ctx_gate_resolve(nullptr, nullptr) == 0);
    CHECK(ctx_gate_resolve(nullptr, "49152") == 49152);
    CHECK(ctx_gate_resolve("1000", "49152") == 1000);
    CHECK(ctx_gate_resolve("0", "49152") == 0);       // an own 0 = this member is never gated
    CHECK(ctx_gate_resolve("", "49152") == 49152);
    CHECK(ctx_gate_resolve("junk", "49152") == 49152);
    CHECK(ctx_gate_resolve("junk", "junk") == 0);
    CHECK(ctx_gate_resolve(nullptr, "0") == 0);
    // 4. env-driven (the thresholds are cached at the first ctx_gate_max call)
    set_env("STRATA_STACK_LONG_CTX", "48k");
    set_env("STRATA_VERIFY_ECAP_MAX_CTX", "32768");
    set_env("STRATA_ADAPT_SWAPS_AUTO_MAX_CTX", nullptr);
    set_env("STRATA_ADAPT_KMISS_MAX_CTX", "0");
    set_env("STRATA_PROMPT_TAIL_MAX_CTX", nullptr);
    CHECK(ctx_gate_max(kCtxEcap) == 32768);
    CHECK(ctx_gate_max(kCtxSwapsAuto) == 49152);
    CHECK(ctx_gate_max(kCtxKmiss) == 0);
    CHECK(ctx_gate_max(kCtxPromptTail) == 49152);
    CHECK(ctx_gate_any());
    CHECK(ctx_gate_member_on(kCtxEcap, 32767) && !ctx_gate_member_on(kCtxEcap, 32768));
    CHECK(ctx_gate_member_on(kCtxKmiss, 10000000));
    CHECK(ctx_gate_banner() == "strata ctx-gate: ECAP off from ctx 32768, SWAPS_AUTO off from ctx 49152, PROMPT_TAIL off from ctx 49152");
    {
        const int64_t none[kCtxMembers] = {0, 0, 0, 0};
        CHECK(ctx_gate_banner_text(none).empty());
    }
    // position and counters
    ctx_gate_set_pos(12345);
    CHECK(ctx_gate_pos() == 12345);
    CHECK(ctx_gate_take_lines().empty());
    ctx_gate_note(kCtxEcap); ctx_gate_note(kCtxEcap); ctx_gate_note(kCtxKmiss);
    CHECK(ctx_gate_take_lines() == "strata ctx-gate: ECAP gated off 2 windows\nstrata ctx-gate: KMISS gated off 1 windows\n");
    CHECK(ctx_gate_take_lines().empty());   // taken: reset
    if (failed == 0) std::printf("ctx_gate_test: ok\n");
    return failed == 0 ? 0 : 1;
}
