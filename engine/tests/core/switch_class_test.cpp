// B3 (switch framework): core/switch_class.hpp.  Combination logic for every class mix, the parse rules, the "nothing printed with every switch
// unset" rule, the INERT list, and the consistency of the engine's catalogue with terminal/data/settings-register.json (the register is the
// source of truth; the engine does not read it, this test does).  No GPU, no model.
//
// Run:  switch_class_test            (STRATA_REGISTER_PATH is compiled in; an argument overrides it)
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <cstdlib>
#include <vector>

#include "strata/core/switch_class.hpp"

namespace sc = strata::switch_class;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stdout, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

namespace {

using Env = std::map<std::string, std::string>;
std::string line_of(const Env& env, const char* mode, const std::vector<std::string>* others = nullptr) {
    return sc::line_for([&](const char* n) -> const char* { auto it = env.find(n); return it == env.end() ? nullptr : it->second.c_str(); }, mode, others);
}

const sc::Entry* find_entry(const std::string& n) {
    for (const sc::Entry& e : sc::kCatalog)
        if (n == e.name) return &e;
    return nullptr;
}

void test_catalog_shape() {
    std::set<std::string> seen;
    std::string prev;
    for (const sc::Entry& e : sc::kCatalog) {
        CHECK(std::strncmp(e.name, "STRATA_", 7) == 0);
        CHECK(prev < e.name);                       // sorted, so unique
        prev = e.name;
        CHECK(seen.insert(e.name).second);
        if (e.requires_ != nullptr) CHECK(find_entry(e.requires_) != nullptr && std::strcmp(e.requires_, e.name) != 0);
        if (e.rule == sc::Rule::OneOf) CHECK(e.arg != nullptr);
    }
    CHECK(sc::kCatalogSize == (int) seen.size());
}

void test_exact_names() {
    for (sc::Exact c : {sc::Exact::E0, sc::Exact::E1, sc::Exact::LOSSY, sc::Exact::UNKNOWN}) {
        sc::Exact back = sc::Exact::E0;
        CHECK(sc::exact_parse(sc::exact_name(c), back) && back == c);
    }
    sc::Exact x = sc::Exact::E0;
    CHECK(!sc::exact_parse("E2", x));
    CHECK(!sc::exact_parse("e0", x));
    CHECK(!sc::exact_parse(nullptr, x));
}

void test_rules() {
    using R = sc::Rule;
    CHECK(!sc::rule_active(R::Flag, nullptr, nullptr));
    CHECK(!sc::rule_active(R::Flag, nullptr, ""));
    CHECK(!sc::rule_active(R::Flag, nullptr, "0"));
    CHECK(!sc::rule_active(R::Flag, nullptr, "off"));
    CHECK(sc::rule_active(R::Flag, nullptr, "1"));
    CHECK(sc::rule_active(R::Flag, nullptr, "on"));
    CHECK(sc::rule_active(R::NonEmpty, nullptr, "/tmp/x"));
    CHECK(!sc::rule_active(R::NonEmpty, nullptr, ""));
    CHECK(sc::rule_active(R::Count, nullptr, "0"));          // ECAP=0 is a cap of zero experts: active
    CHECK(sc::rule_active(R::Count, nullptr, "9"));
    CHECK(!sc::rule_active(R::Count, nullptr, "-1"));
    CHECK(!sc::rule_active(R::Count, nullptr, "a"));
    CHECK(!sc::rule_active(R::Count, nullptr, ""));
    CHECK(sc::rule_active(R::IntNonZero, nullptr, "2"));
    CHECK(!sc::rule_active(R::IntNonZero, nullptr, "0"));
    CHECK(!sc::rule_active(R::IntNonZero, nullptr, "x"));
    CHECK(sc::rule_active(R::FloatPos, nullptr, "2.5"));
    CHECK(!sc::rule_active(R::FloatPos, nullptr, "0"));
    CHECK(sc::rule_active(R::FirstIs1, nullptr, "1"));
    CHECK(!sc::rule_active(R::FirstIs1, nullptr, "0"));
    CHECK(sc::rule_active(R::OneOf, "1|check", "check"));
    CHECK(sc::rule_active(R::OneOf, "1|check", "1"));
    CHECK(!sc::rule_active(R::OneOf, "1|check", "chec"));
    CHECK(!sc::rule_active(R::OneOf, "1|check", "11"));
    CHECK(sc::rule_active(R::OneOf, "3", "3"));
    CHECK(!sc::rule_active(R::OneOf, "3", "2"));
    CHECK(sc::rule_active(R::KW, nullptr, "2,4"));
    CHECK(!sc::rule_active(R::KW, nullptr, "5,4"));
    CHECK(!sc::rule_active(R::KW, nullptr, "1,9"));
    CHECK(!sc::rule_active(R::KW, nullptr, "2"));
}

void test_combine_mixes() {
    using I = sc::Item;
    using E = sc::Exact;
    // nothing on: no switch active, bit-exact, no line
    {
        const sc::Result r = sc::combine({});
        CHECK(!r.any && r.bit_exact && r.inert.empty());
    }
    // every class alone, and every pair
    const std::vector<E> cls = {E::E0, E::E1, E::LOSSY, E::UNKNOWN};
    for (E a : cls)
        for (E b : cls) {
            const sc::Result r = sc::combine({I{"A", a, ""}, I{"B", b, ""}});
            CHECK(r.any);
            CHECK(r.bit_exact == (a == E::E0 && b == E::E0));   // exact only when everybody proved E0; UNKNOWN counts as NO
            const std::string l = sc::format_line(r);
            CHECK(l.find("= yes") != std::string::npos || l.find("= NO") != std::string::npos);
            CHECK((l.find("= yes") != std::string::npos) == r.bit_exact);
            CHECK((l.find("[LOSSY:") != std::string::npos) == (a == E::LOSSY || b == E::LOSSY));
            CHECK((l.find("[E1:") != std::string::npos) == (a == E::E1 || b == E::E1));
            CHECK((l.find("[UNKNOWN:") != std::string::npos) == (a == E::UNKNOWN || b == E::UNKNOWN));
        }
    // the line of the brief
    {
        const sc::Result r = sc::combine({I{"A", E::LOSSY, ""}, I{"B", E::LOSSY, ""}, I{"C", E::E1, ""}, I{"D", E::E1, ""}, I{"E", E::UNKNOWN, ""}, I{"F", E::E0, ""}});
        CHECK(sc::format_line(r) == "strata combination: bit-exact against the stock build = NO [LOSSY: A,B] [E1: C,D] [UNKNOWN: E]");
    }
    CHECK(sc::format_line(sc::combine({I{"F", E::E0, ""}})) == "strata combination: bit-exact against the stock build = yes");
    // a modifier without its switch is inert: not counted, listed
    {
        const sc::Result r = sc::combine({I{"M", E::LOSSY, "P"}});
        CHECK(!r.any && r.bit_exact && r.inert.size() == 1);
        CHECK(sc::format_line(r) == "strata combination: bit-exact against the stock build = yes [INERT: M (needs P)]");
        const sc::Result r2 = sc::combine({I{"M", E::LOSSY, "P"}, I{"P", E::E0, ""}});
        CHECK(r2.any && !r2.bit_exact && r2.inert.empty() && r2.lossy.size() == 1);
    }
}

void test_line_rules() {
    // every catalogued switch unset: nothing at all
    CHECK(line_of({}, nullptr).empty());
    CHECK(line_of({}, "").empty());
    CHECK(line_of({}, "0").empty());
    // values the readers refuse are not "set"
    CHECK(line_of({{"STRATA_ADAPT_KMISS", "9,1"}, {"STRATA_VERIFY_DEFER_CPU", "0"}, {"STRATA_PF_GEMM", "0"}, {"STRATA_VERIFY_ECAP", "x"}}, nullptr).empty());
    // STRATA_SWITCH_CLASS_LINE=1 prints on a bare start
    CHECK(line_of({}, "1") == "strata combination: bit-exact against the stock build = yes");
    // one E0 switch: yes
    CHECK(line_of({{"STRATA_Q2_FAST", "1"}}, nullptr) == "strata combination: bit-exact against the stock build = yes");
    // ECAP: LOSSY; ECAP=0 counts; its modifier counts only with it
    CHECK(line_of({{"STRATA_VERIFY_ECAP", "0"}}, nullptr) == "strata combination: bit-exact against the stock build = NO [LOSSY: STRATA_VERIFY_ECAP]");
    CHECK(line_of({{"STRATA_VERIFY_ECAP_MIN_ROWS", "9"}}, nullptr) ==
          "strata combination: bit-exact against the stock build = yes [INERT: STRATA_VERIFY_ECAP_MIN_ROWS (needs STRATA_VERIFY_ECAP)]");
    CHECK(line_of({{"STRATA_VERIFY_ECAP", "3"}, {"STRATA_VERIFY_ECAP_MIN_ROWS", "9"}}, nullptr) ==
          "strata combination: bit-exact against the stock build = NO [LOSSY: STRATA_VERIFY_ECAP,STRATA_VERIFY_ECAP_MIN_ROWS]");
    // the arena + overlap recipe (E1) with ECAP (LOSSY) and a switch nobody classified (UNKNOWN)
    const std::string l = line_of({{"STRATA_ADAPT_OVERLAP", "1"}, {"STRATA_RAM_KEEP_GIB", "2"}, {"STRATA_VERIFY_ECAP", "9"}, {"STRATA_PF_GEMM", "1"}}, nullptr);
    CHECK(l == "strata combination: bit-exact against the stock build = NO [LOSSY: STRATA_VERIFY_ECAP] [E1: STRATA_ADAPT_OVERLAP,STRATA_RAM_KEEP_GIB] [UNKNOWN: STRATA_PF_GEMM]");
    // =2: every other STRATA_* name of the environment is UNKNOWN (the switch of the line itself is not)
    const std::vector<std::string> others = {"STRATA_Q2_FAST", "STRATA_SOMETHING_NEW", "STRATA_SWITCH_CLASS_LINE"};
    CHECK(line_of({{"STRATA_Q2_FAST", "1"}}, "2", &others) == "strata combination: bit-exact against the stock build = NO [UNKNOWN: STRATA_SOMETHING_NEW]");
    CHECK(line_of({{"STRATA_Q2_FAST", "1"}}, "1", &others) == "strata combination: bit-exact against the stock build = yes");
}

// the process-level entry point: nothing with every catalogued switch unset, one line once a switch is set, never a second line
void test_report_once() {
#if defined(_WIN32)
    _putenv_s("STRATA_VERIFY_ECAP", "");   // an empty value is "unset" for a Count rule
#endif
    CHECK(!sc::report_combination());          // nothing set: nothing printed (and the once-flag stays free)
#if defined(_WIN32)
    _putenv_s("STRATA_VERIFY_ECAP", "3");
#else
    setenv("STRATA_VERIFY_ECAP", "3", 1);
#endif
    CHECK(sc::report_combination());           // one line to stderr
    CHECK(!sc::report_combination());          // once per process
}

// ---- the register (settings-register.json: indent 1, entries at 2 spaces, fields at 3, CRLF or LF)
struct Reg {
    std::string exactness;
    std::vector<std::string> requires_;
    std::vector<std::string> conflict_with;
};

bool load_register(const char* path, std::map<std::string, Reg>& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::string line, cur;
    bool in_req = false;
    auto val = [](const std::string& l, size_t from) {   // the first quoted string after position `from`
        const size_t a = l.find('"', from);
        if (a == std::string::npos) return std::string();
        const size_t b = l.find('"', a + 1);
        return b == std::string::npos ? std::string() : l.substr(a + 1, b - a - 1);
    };
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("   \"name\": \"", 0) == 0) { cur = val(line, 10); out[cur]; in_req = false; continue; }
        if (cur.empty()) continue;
        if (line.rfind("   \"exactness\": ", 0) == 0) { out[cur].exactness = val(line, 15); continue; }
        if (line.rfind("   \"requires\": [", 0) == 0) { in_req = line.find(']') == std::string::npos; if (!in_req) {/* inline list */ } continue; }
        if (in_req) {
            if (line.rfind("   ]", 0) == 0) { in_req = false; continue; }
            out[cur].requires_.push_back(val(line, 0));
            continue;
        }
        if (line.rfind("     \"with\": ", 0) == 0) out[cur].conflict_with.push_back(val(line, 11));
    }
    return !out.empty();
}

void test_register(const char* path) {
    std::map<std::string, Reg> reg;
    if (!load_register(path, reg)) { std::fprintf(stdout, "FAIL cannot read the register %s\n", path); ++failed; return; }
    std::printf("register: %zu entries\n", reg.size());
    // every catalogued switch is in the register with the same class and the same requires
    for (const sc::Entry& e : sc::kCatalog) {
        auto it = reg.find(e.name);
        if (it == reg.end()) { std::fprintf(stdout, "FAIL %s is not in the register\n", e.name); ++failed; continue; }
        sc::Exact c = sc::Exact::E0;
        if (!sc::exact_parse(it->second.exactness.c_str(), c)) { std::fprintf(stdout, "FAIL %s has no valid exactness in the register ('%s')\n", e.name, it->second.exactness.c_str()); ++failed; continue; }
        if (c != e.cls) { std::fprintf(stdout, "FAIL %s: engine %s, register %s\n", e.name, sc::exact_name(e.cls), sc::exact_name(c)); ++failed; }
        std::vector<std::string> want;
        if (e.requires_ != nullptr) want.push_back(e.requires_);
        if (want != it->second.requires_) { std::fprintf(stdout, "FAIL %s: requires differ between the engine and the register\n", e.name); ++failed; }
    }
    // the other way: a register class of E0 / E1 / LOSSY (somebody proved it) must be in the catalogue, else the line would say yes for it.
    // STRATA_SWITCH_CLASS_LINE is the switch of the line itself (reporting only).
    for (const auto& kv : reg) {
        sc::Exact c = sc::Exact::UNKNOWN;
        if (!kv.second.exactness.empty() && !sc::exact_parse(kv.second.exactness.c_str(), c)) { std::fprintf(stdout, "FAIL %s: exactness '%s' is not a class\n", kv.first.c_str(), kv.second.exactness.c_str()); ++failed; continue; }
        if (c != sc::Exact::UNKNOWN && kv.first != "STRATA_SWITCH_CLASS_LINE" && find_entry(kv.first) == nullptr) {
            std::fprintf(stdout, "FAIL %s is %s in the register but not in the engine catalogue\n", kv.first.c_str(), kv.second.exactness.c_str());
            ++failed;
        }
        for (const std::string& r : kv.second.requires_)
            if (reg.find(r) == reg.end()) { std::fprintf(stdout, "FAIL %s requires %s, not in the register\n", kv.first.c_str(), r.c_str()); ++failed; }
        for (const std::string& w : kv.second.conflict_with)
            if (reg.find(w) == reg.end()) { std::fprintf(stdout, "FAIL %s conflicts with %s, not in the register\n", kv.first.c_str(), w.c_str()); ++failed; }
    }
    CHECK(reg.count("STRATA_SWITCH_CLASS_LINE") == 1);
}

}  // namespace

int main(int argc, char** argv) {
    test_catalog_shape();
    test_exact_names();
    test_rules();
    test_combine_mixes();
    test_line_rules();
    test_report_once();
#ifdef STRATA_REGISTER_PATH
    test_register(argc > 1 ? argv[1] : STRATA_REGISTER_PATH);
#else
    if (argc > 1) test_register(argv[1]);
    else { std::fprintf(stdout, "FAIL no register path (pass it as the argument)\n"); ++failed; }
#endif
    if (failed != 0) { std::printf("switch_class_test: %d FAILED\n", failed); return 1; }
    std::printf("switch_class_test: OK\n");
    return 0;
}
