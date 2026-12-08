#pragma once
// B3 (switch framework): every switch declares an exactness class, and every start says in ONE line whether the switches that are set keep the
// output bit-exact against the stock build.  Pure host logic (no GPU, no file access): host test tests/core/switch_class_test.cpp.
//
//   strata combination: bit-exact against the stock build = yes|NO [LOSSY: A,B] [E1: C,D] [UNKNOWN: E] [INERT: F (needs G)]
//
// Classes (the vocabulary of MOD_PLAN / TEST_LEDGER):
//   E0       bit-exact: the output is identical to the stock build (argued or proven by a parity test: the evidence is in the registry)
//   E1       same math, other last bits (summation order, placement of the work on the CPU or the GPU, another library solution)
//   LOSSY    changes the output (a cap, a skip, an FP16 operand, ...)
//   UNKNOWN  nobody proved a class: counts as NOT bit-exact and is listed (a switch is exact only when somebody proved it)
// "yes" needs every active switch to be E0.  The line is printed once per process, and only when a catalogued switch is set (or
// STRATA_SWITCH_CLASS_LINE=1 asks for it on a bare start); with every catalogued switch unset NOTHING is printed.
//
// The table below is the engine's copy of the classes; terminal/data/settings-register.json is the source of truth (fields "exactness",
// "exactness_evidence", "requires", "conflicts"; tools/settings_register.py --classify) and tests/core/switch_class_test.cpp plus
// tools/test_switch_class.py fail when the two differ.  The engine does not read the register.
//
// Reading the environment is a function the caller passes in (std::getenv in the engine, a map in the test).  Switches are matched by
// the same parse rule the code that reads them uses (Rule below); a variable that is set but that its reader would refuse is not active.
// STRATA_SWITCH_CLASS_LINE=2 also lists every other STRATA_* variable of the environment as UNKNOWN (the catalogue is not complete: a
// variable it does not know is invisible to the default line).
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata::switch_class {

enum class Exact { E0, E1, LOSSY, UNKNOWN };

inline const char* exact_name(Exact c) {
    switch (c) {
        case Exact::E0: return "E0";
        case Exact::E1: return "E1";
        case Exact::LOSSY: return "LOSSY";
        case Exact::UNKNOWN: break;
    }
    return "UNKNOWN";
}
inline bool exact_parse(const char* s, Exact& out) {
    if (s == nullptr) return false;
    for (Exact c : {Exact::E0, Exact::E1, Exact::LOSSY, Exact::UNKNOWN})
        if (std::strcmp(s, exact_name(c)) == 0) { out = c; return true; }
    return false;
}
/// worse = further from the stock output: E0 < E1 < LOSSY; UNKNOWN is treated as not exact but ranks below LOSSY in the text
inline int exact_rank(Exact c) { return c == Exact::E0 ? 0 : c == Exact::E1 ? 1 : c == Exact::UNKNOWN ? 2 : 3; }

/// how a value turns the switch on (the parse rule of the code that reads it)
enum class Rule {
    Flag,        // set, not empty, and not 0 / off / false / no
    NonEmpty,    // set and not empty (a path, a list)
    Count,       // a non-negative integer (0 is a value: STRATA_VERIFY_ECAP=0)
    IntNonZero,  // atoi(v) != 0
    FloatPos,    // atof(v) > 0
    FirstIs1,    // v[0] == '1'
    OneOf,       // the value is one of the '|'-separated words in `arg`
    KW,          // "k,W" with 1 <= k <= W <= 8
};

struct Entry {
    const char* name;
    Exact cls;
    Rule rule;
    const char* arg;        // OneOf: the words; else nullptr
    const char* requires_;  // the switch this one only modifies (inert without it); nullptr if none
};

/// The catalogue (one line per switch; keep the names sorted).  Only switches with evidence for a class, and the switches of the Phase A / tuning
/// specs whose class is still UNKNOWN, are here: the registry holds the evidence text.
inline constexpr Entry kCatalog[] = {
    {"STRATA_ADAPT_KMISS", Exact::E1, Rule::KW, nullptr, nullptr},
    {"STRATA_ADAPT_OVERLAP", Exact::E1, Rule::FirstIs1, nullptr, nullptr},
    {"STRATA_ADAPT_SWAPS_AUTO", Exact::E1, Rule::FirstIs1, nullptr, nullptr},
    {"STRATA_BANDIT", Exact::UNKNOWN, Rule::NonEmpty, nullptr, nullptr},
    {"STRATA_BANDIT_CORRECT", Exact::UNKNOWN, Rule::Flag, nullptr, "STRATA_BANDIT"},
    {"STRATA_BANDIT_EXACT", Exact::UNKNOWN, Rule::Count, nullptr, "STRATA_BANDIT"},
    {"STRATA_BANDIT_LOG", Exact::E0, Rule::Flag, nullptr, "STRATA_BANDIT"},
    {"STRATA_DF2_GEMM_NCOLS", Exact::E0, Rule::OneOf, "1", nullptr},
    {"STRATA_DRAFT_ROUTE_MTP_MIN", Exact::UNKNOWN, Rule::Count, nullptr, nullptr},
    {"STRATA_EXP9_DOWN", Exact::E0, Rule::NonEmpty, nullptr, "STRATA_EXP_MODE"},
    {"STRATA_EXP_MODE", Exact::UNKNOWN, Rule::Count, nullptr, nullptr},
    {"STRATA_GDN_CHUNKED", Exact::LOSSY, Rule::IntNonZero, nullptr, nullptr},
    {"STRATA_HIPBLASLT_AUTOTUNE", Exact::E1, Rule::OneOf, "1|on|true|yes", nullptr},
    {"STRATA_HIPBLASLT_AUTOTUNE_BUDGET_S", Exact::E1, Rule::NonEmpty, nullptr, "STRATA_HIPBLASLT_AUTOTUNE"},
    {"STRATA_HIPBLASLT_AUTOTUNE_CACHE", Exact::E1, Rule::NonEmpty, nullptr, "STRATA_HIPBLASLT_AUTOTUNE"},
    {"STRATA_HIPBLASLT_HEURISTIC", Exact::E1, Rule::Flag, nullptr, nullptr},
    {"STRATA_HIPBLASLT_REPORT", Exact::E0, Rule::Flag, nullptr, nullptr},
    {"STRATA_HIPBLASLT_TUNING", Exact::UNKNOWN, Rule::NonEmpty, nullptr, nullptr},
    {"STRATA_NAN_CTX", Exact::E0, Rule::FirstIs1, nullptr, nullptr},
    {"STRATA_NAN_RESTART", Exact::E0, Rule::IntNonZero, nullptr, nullptr},
    {"STRATA_PF_GEMM", Exact::UNKNOWN, Rule::FirstIs1, nullptr, nullptr},
    {"STRATA_PROMPT_TAIL", Exact::E1, Rule::IntNonZero, nullptr, nullptr},
    {"STRATA_PROMPT_TAIL_W", Exact::E1, Rule::NonEmpty, nullptr, "STRATA_PROMPT_TAIL"},
    {"STRATA_Q2_FAST", Exact::E0, Rule::FirstIs1, nullptr, nullptr},
    {"STRATA_Q36_FA_FAST", Exact::E0, Rule::FirstIs1, nullptr, nullptr},
    {"STRATA_Q36_FA_LAZY", Exact::E1, Rule::IntNonZero, nullptr, nullptr},
    {"STRATA_Q36_PREFILL_TIMING", Exact::E0, Rule::FirstIs1, nullptr, nullptr},
    {"STRATA_RAM_KEEP_GIB", Exact::E1, Rule::FloatPos, nullptr, nullptr},
    {"STRATA_RDNA_MMVQ_WAVE", Exact::E0, Rule::OneOf, "3", nullptr},
    {"STRATA_SPEC_ADAPT_MTP", Exact::E1, Rule::FirstIs1, nullptr, nullptr},
    {"STRATA_SWAP_BUDGET_CLOCK", Exact::E1, Rule::OneOf, "1", "STRATA_ADAPT_SWAPS_AUTO"},
    {"STRATA_VERIFY_DEFER_CPU", Exact::LOSSY, Rule::OneOf, "1|check", nullptr},
    {"STRATA_VERIFY_DEFER_CPU_TOP", Exact::LOSSY, Rule::NonEmpty, nullptr, "STRATA_VERIFY_DEFER_CPU"},
    {"STRATA_VERIFY_ECAP", Exact::LOSSY, Rule::Count, nullptr, nullptr},
    {"STRATA_VERIFY_ECAP_MIN_ROWS", Exact::LOSSY, Rule::Count, nullptr, "STRATA_VERIFY_ECAP"},
};
inline constexpr int kCatalogSize = (int) (sizeof(kCatalog) / sizeof(kCatalog[0]));

inline bool word_off(const char* v) {
    return std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "no") == 0;
}

/// does value `v` (nullptr = unset) turn the switch on, by its parse rule
inline bool rule_active(Rule r, const char* arg, const char* v) {
    if (v == nullptr) return false;
    switch (r) {
        case Rule::Flag: return v[0] != '\0' && !word_off(v);
        case Rule::NonEmpty: return v[0] != '\0';
        case Rule::Count: {
            if (v[0] == '\0') return false;
            for (const char* p = v; *p; ++p)
                if (*p < '0' || *p > '9') return false;
            return true;
        }
        case Rule::IntNonZero: return v[0] != '\0' && std::atoi(v) != 0;
        case Rule::FloatPos: return v[0] != '\0' && std::atof(v) > 0.0;
        case Rule::FirstIs1: return v[0] == '1';
        case Rule::OneOf: {
            if (arg == nullptr) return false;
            const size_t n = std::strlen(v);
            const char* p = arg;
            while (*p) {
                const char* e = std::strchr(p, '|');
                const size_t len = e ? (size_t) (e - p) : std::strlen(p);
                if (len == n && std::strncmp(p, v, n) == 0) return true;
                if (!e) break;
                p = e + 1;
            }
            return false;
        }
        case Rule::KW: {
            int k = 0, w = 0;
            return std::sscanf(v, "%d,%d", &k, &w) == 2 && k >= 1 && w >= k && w <= 8;
        }
    }
    return false;
}

struct Item {
    std::string name;
    Exact cls = Exact::UNKNOWN;
    std::string requires_;   // empty: none
};

struct Result {
    bool any = false;                     // at least one switch is active
    bool bit_exact = true;                // every active switch is E0
    std::vector<std::string> lossy, e1, unknown, e0;
    std::vector<std::string> inert;       // "NAME (needs PARENT)": set, but the switch it modifies is not
};

/// the combination of the switches that are on.  A switch with `requires_` counts only when that one is on too (otherwise it is inert).
inline Result combine(const std::vector<Item>& on) {
    Result r;
    auto is_on = [&](const std::string& n) {
        for (const Item& i : on)
            if (i.name == n) return true;
        return false;
    };
    for (const Item& i : on) {
        if (!i.requires_.empty() && !is_on(i.requires_)) { r.inert.push_back(i.name + " (needs " + i.requires_ + ")"); continue; }
        r.any = true;
        switch (i.cls) {
            case Exact::E0: r.e0.push_back(i.name); break;
            case Exact::E1: r.e1.push_back(i.name); r.bit_exact = false; break;
            case Exact::LOSSY: r.lossy.push_back(i.name); r.bit_exact = false; break;
            case Exact::UNKNOWN: r.unknown.push_back(i.name); r.bit_exact = false; break;
        }
    }
    return r;
}

inline std::string join(const std::vector<std::string>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + v[i];
    return s;
}

/// "strata combination: bit-exact against the stock build = yes|NO [LOSSY: A,B] [E1: C,D] [UNKNOWN: E] [INERT: F (needs G)]"
inline std::string format_line(const Result& r) {
    std::string s = std::string("strata combination: bit-exact against the stock build = ") + (r.bit_exact ? "yes" : "NO");
    if (!r.lossy.empty()) s += " [LOSSY: " + join(r.lossy) + "]";
    if (!r.e1.empty()) s += " [E1: " + join(r.e1) + "]";
    if (!r.unknown.empty()) s += " [UNKNOWN: " + join(r.unknown) + "]";
    if (!r.inert.empty()) s += " [INERT: " + join(r.inert) + "]";
    return s;
}

/// the catalogued switches that are on (and, with `all_strata`, every other STRATA_* name given as UNKNOWN)
template <class Get>
std::vector<Item> active_switches(Get get, const std::vector<std::string>* other_names = nullptr) {
    std::vector<Item> on;
    for (const Entry& e : kCatalog)
        if (rule_active(e.rule, e.arg, get(e.name))) on.push_back({e.name, e.cls, e.requires_ ? e.requires_ : ""});
    if (other_names != nullptr)
        for (const std::string& n : *other_names) {
            bool known = false;
            for (const Entry& e : kCatalog)
                if (n == e.name) { known = true; break; }
            if (!known && n != "STRATA_SWITCH_CLASS_LINE") on.push_back({n, Exact::UNKNOWN, ""});
        }
    return on;
}

/// The line to print, or "" for none.  `mode`: STRATA_SWITCH_CLASS_LINE (nullptr / "" / "0" = default, "1" = print even when nothing is set,
/// "2" = print, and list every other STRATA_* variable of `other_names` as UNKNOWN).
template <class Get>
std::string line_for(Get get, const char* mode, const std::vector<std::string>* other_names = nullptr) {
    const bool force = mode != nullptr && (mode[0] == '1' || mode[0] == '2');
    const bool all = mode != nullptr && mode[0] == '2';
    const Result r = combine(active_switches(get, all ? other_names : nullptr));
    if (!r.any && r.inert.empty() && !force) return std::string();
    return format_line(r);
}

#if defined(__APPLE__)
#include <crt_externs.h>
#elif !defined(_WIN32)
extern "C" char** environ;
#endif
/// the names of the STRATA_* variables in the process environment
inline std::vector<std::string> environment_strata_names() {
    std::vector<std::string> names;
#if defined(__APPLE__)
    char** env = *_NSGetEnviron();
#elif defined(_WIN32)
    char** env = _environ;   // <stdlib.h>
#else
    char** env = environ;
#endif
    for (; env != nullptr && *env != nullptr; ++env)
        if (std::strncmp(*env, "STRATA_", 7) == 0) {
            const char* eq = std::strchr(*env, '=');
            if (eq != nullptr) names.emplace_back(*env, (size_t) (eq - *env));
        }
    return names;
}

/// Call once, after the command line and the settings of the launcher are in the environment and before the engine reads its switches (so a
/// default the engine applies itself is not counted as a user's switch).  Prints at most one line to stderr; nothing when no catalogued
/// switch is set and STRATA_SWITCH_CLASS_LINE is not 1 / 2.
inline bool report_combination() {
    static std::atomic<bool> said{false};
    if (said.load(std::memory_order_relaxed)) return false;
    const char* mode = std::getenv("STRATA_SWITCH_CLASS_LINE");
    const bool all = mode != nullptr && mode[0] == '2';
    std::vector<std::string> others;
    if (all) others = environment_strata_names();
    const std::string line = line_for([](const char* n) { return std::getenv(n); }, mode, all ? &others : nullptr);
    if (line.empty() || said.exchange(true, std::memory_order_relaxed)) return false;
    std::fprintf(stderr, "%s\n", line.c_str());
    return true;
}

}  // namespace strata::switch_class
