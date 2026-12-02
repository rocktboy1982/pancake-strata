#pragma once
// Context-length gate for the daily stack's members (owner order 2026-12-02: no member is dropped; the long-decode loss at
// 64K, spec 1022: stack with DFlash2 longdec64k 75.9 tok/s vs base 83.1, is mitigated by switching a member OFF per request
// by its context length, with no restart).  Spec 1031 measures the gates.
//
// The rule is one function: ctx_gate_on(ctx_tokens, max_ctx).  max_ctx <= 0 means "no gate": the member is always on, which
// is the DEFAULT, so with no env set every path is byte-identical to the build without this header.  The gate only ever SKIPS
// a member; it never changes anything else.
//
// Env (all read once per process; a value is a whole number of tokens, with an optional k / K suffix = 1024):
//   STRATA_VERIFY_ECAP_MAX_CTX=N         ECAP is not applied in a verify window whose start position is >= N
//   STRATA_ADAPT_SWAPS_AUTO_MAX_CTX=N    the adaptive tier's swap count is the fixed --adapt-swaps (no auto climb) in rounds
//                                        decided at a position >= N
//   STRATA_ADAPT_KMISS_MAX_CTX=N         the adaptive tiers admit by the usage gain (as without STRATA_ADAPT_KMISS) in rounds
//                                        decided at a position >= N
//   STRATA_PROMPT_TAIL_MAX_CTX=N         the prompt-tail round is skipped after a prompt of N tokens or more
//   STRATA_STACK_LONG_CTX=N              applied to every member above that has no own override (0 or unset: off).  An own
//                                        variable set to 0 means "this member is never gated", whatever the global says.
// The context length is the request's position (the window's start position in the session, reused prefix included), never
// the engine's --max-context.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace strata::core {

/// true = the member runs.  max_ctx <= 0: no gate (always on).  Gated off from ctx >= max_ctx.
inline bool ctx_gate_on(int64_t ctx_tokens, int64_t max_ctx) { return max_ctx <= 0 || ctx_tokens < max_ctx; }

/// A threshold's text: -1 unset or empty, -2 not a whole number (digits, optional k / K suffix), else the tokens (>= 0).
inline int64_t ctx_gate_parse(const char* v) {
    if (v == nullptr || v[0] == '\0') return -1;
    char* end = nullptr;
    const long long n = std::strtoll(v, &end, 10);
    if (end == v || n < 0) return -2;
    if (*end == 'k' || *end == 'K') {
        ++end;
        if (*end != '\0') return -2;
        return (int64_t) n * 1024;
    }
    if (*end != '\0') return -2;
    return (int64_t) n;
}

/// The threshold of one member from its own variable's text and the global one's: an own value (also 0 = never gated) wins;
/// else the global value; unset, empty or malformed texts mean "no gate" (0).
inline int64_t ctx_gate_resolve(const char* own, const char* global) {
    const int64_t o = ctx_gate_parse(own);
    if (o >= 0) return o;
    const int64_t g = ctx_gate_parse(global);
    return g > 0 ? g : 0;
}

enum CtxMember : int { kCtxEcap = 0, kCtxSwapsAuto = 1, kCtxKmiss = 2, kCtxPromptTail = 3, kCtxMembers = 4 };

inline const char* ctx_gate_env_name(int m) {
    static const char* const names[kCtxMembers] = {"STRATA_VERIFY_ECAP_MAX_CTX", "STRATA_ADAPT_SWAPS_AUTO_MAX_CTX",
                                                   "STRATA_ADAPT_KMISS_MAX_CTX", "STRATA_PROMPT_TAIL_MAX_CTX"};
    return names[m];
}
inline const char* ctx_gate_label(int m) {
    static const char* const labels[kCtxMembers] = {"ECAP", "SWAPS_AUTO", "KMISS", "PROMPT_TAIL"};
    return labels[m];
}

/// The member's threshold, 0 = no gate (cached at the first call).
inline int64_t ctx_gate_max(int m) {
    static const struct Cache {
        int64_t v[kCtxMembers];
        Cache() {
            // (literal names, so tools/settings_register.py sees every variable)
            const char* g = std::getenv("STRATA_STACK_LONG_CTX");
            v[kCtxEcap] = ctx_gate_resolve(std::getenv("STRATA_VERIFY_ECAP_MAX_CTX"), g);
            v[kCtxSwapsAuto] = ctx_gate_resolve(std::getenv("STRATA_ADAPT_SWAPS_AUTO_MAX_CTX"), g);
            v[kCtxKmiss] = ctx_gate_resolve(std::getenv("STRATA_ADAPT_KMISS_MAX_CTX"), g);
            v[kCtxPromptTail] = ctx_gate_resolve(std::getenv("STRATA_PROMPT_TAIL_MAX_CTX"), g);
        }
    } c;
    return c.v[m];
}

/// The request position the adaptive tiers' rounds use: Verifier::run stores each window's start position, the serve loop
/// stores the prompt length when a prompt ends.  One relaxed store a window.
inline std::atomic<int64_t>& ctx_gate_pos_ref() {
    static std::atomic<int64_t> p{0};
    return p;
}
inline void ctx_gate_set_pos(int64_t pos) { ctx_gate_pos_ref().store(pos, std::memory_order_relaxed); }
inline int64_t ctx_gate_pos() { return ctx_gate_pos_ref().load(std::memory_order_relaxed); }

/// true = member m runs at context ctx (no gate configured: always).
inline bool ctx_gate_member_on(int m, int64_t ctx) { return ctx_gate_on(ctx, ctx_gate_max(m)); }

inline std::atomic<int64_t>* ctx_gate_counters() {
    static std::atomic<int64_t> c[kCtxMembers];
    return c;
}
/// One window / round / prompt in which member m was gated off.
inline void ctx_gate_note(int m) { ctx_gate_counters()[m].fetch_add(1, std::memory_order_relaxed); }

/// Any member gated at all.
inline bool ctx_gate_any() {
    for (int i = 0; i < kCtxMembers; ++i)
        if (ctx_gate_max(i) > 0) return true;
    return false;
}

/// The engine-start line, "strata ctx-gate: ECAP off from ctx 49152, KMISS off from ctx 49152"; empty when nothing is gated.
inline std::string ctx_gate_banner_text(const int64_t* max_ctx) {
    std::string s;
    for (int i = 0; i < kCtxMembers; ++i) {
        if (max_ctx[i] <= 0) continue;
        s += s.empty() ? "strata ctx-gate: " : ", ";
        s += std::string(ctx_gate_label(i)) + " off from ctx " + std::to_string((long long) max_ctx[i]);
    }
    return s;
}
inline std::string ctx_gate_banner() {
    int64_t m[kCtxMembers];
    for (int i = 0; i < kCtxMembers; ++i) m[i] = ctx_gate_max(i);
    return ctx_gate_banner_text(m);
}
/// Print the banner once (stderr); nothing when no gate is set.
inline void ctx_gate_print_banner() {
    static bool done = false;
    if (done) return;
    done = true;
    const std::string s = ctx_gate_banner();
    if (!s.empty()) std::fprintf(stderr, "%s\n", s.c_str());
}

/// The counts since the last call, one line per member that was gated ("strata ctx-gate: ECAP gated off 311 windows"), and
/// the counters reset.  Empty when nothing was gated (always, with no env set).
inline std::string ctx_gate_take_lines() {
    std::string s;
    std::atomic<int64_t>* c = ctx_gate_counters();
    for (int i = 0; i < kCtxMembers; ++i) {
        const int64_t n = c[i].exchange(0, std::memory_order_relaxed);
        if (n > 0) s += "strata ctx-gate: " + std::string(ctx_gate_label(i)) + " gated off " + std::to_string((long long) n) + " windows\n";
    }
    return s;
}
inline void ctx_gate_print_request_lines() {
    const std::string s = ctx_gate_take_lines();
    if (!s.empty()) std::fputs(s.c_str(), stderr);
}

}  // namespace strata::core
