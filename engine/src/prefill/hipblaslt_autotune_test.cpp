// src/prefill/hipblaslt_autotune_test.cpp - host-only test of hipblaslt_autotune.hpp (hipBLASLt program T5, STRATA_HIPBLASLT_AUTOTUNE) and of the
// shared timing helpers.  A fake library (AutotuneBackend) with scripted candidates, accuracy and times drives the whole loop; no GPU, no ROCm.
// What it does NOT cover: the real hipBLASLt adapter, the device error kernels, the clock ramp and the real timings (src/prefill/gemm.cu; box only).
#include "hipblaslt_autotune.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace strata::prefill::hipblaslt;

static int g_fails = 0;
static int g_total = 0;
#define CHECK(c) do { ++g_total; if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_fails; } } while (0)

namespace {

bool has(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

EnvGetter env_of(const std::vector<std::pair<std::string, std::string>>& kv) {
    return [kv](const char* name) -> const char* {
        for (const auto& p : kv)
            if (p.first == name) return p.second.c_str();
        return nullptr;
    };
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() / ("strata-hipblaslt-autotune-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

AutoShape shape(InputType t, int n, int k, int ldy, int tt) {
    AutoShape s;
    s.type = t;
    s.n = n;
    s.k = k;
    s.ldy = ldy;
    s.t = tt;
    return s;
}

AutoCand cand(int h, int id, uint64_t ws = 0, const std::string& name = "") {
    AutoCand c;
    c.heur_index = h;
    c.solution_id = id;
    c.sol_hash = fnv1a64("sol" + std::to_string(id));
    c.kern_hash = fnv1a64("kern" + std::to_string(id));
    c.workspace = ws;
    c.name = name.empty() ? "sol" + std::to_string(id) : name;
    return c;
}

// A scripted library.  `ms[i]` is candidate i's time, `ref_ms` the reference algorithm's; the clock advances by what a real run would take.
struct Fake final : AutotuneBackend {
    struct Script {
        std::vector<AutoCand> cands;
        std::vector<double> ms;
        std::vector<double> rel;          // accuracy error per candidate (default 0)
        std::vector<bool> refuse_batch;   // batch() fails for this candidate
        double ref_ms = 5.0;
        bool query_fail = false;
        bool begin_fail = false;
    };
    std::map<AutoShape, Script> scripts;
    double clock = 0.0;
    double ramp_cost_scale = 1.0;
    AutoShape cur;
    int begins = 0, ends = 0, ramps = 0, queries = 0;
    double ramp_total = 0;
    std::vector<int> batches;             // entries run, in order

    double now() const { return clock; }
    bool candidates(const AutoShape& s, int top_n, std::vector<AutoCand>& out, std::string& err) override {
        ++queries;
        const auto it = scripts.find(s);
        if (it == scripts.end() || it->second.query_fail) {
            err = "scripted failure";
            return false;
        }
        out = it->second.cands;
        if ((int) out.size() > top_n) out.resize((size_t) top_n);
        cur = s;
        return true;
    }
    bool begin(const AutoShape& s, std::string& why) override {
        ++begins;
        cur = s;
        if (scripts[s].begin_fail) {
            why = "scripted memory failure";
            return false;
        }
        clock += 0.01;
        return true;
    }
    AutoErr check(size_t i) override {
        const Script& sc = scripts[cur];
        AutoErr e;
        e.launched = true;
        e.rel_l2 = i < sc.rel.size() ? sc.rel[i] : 0.0;
        clock += 0.002;
        return e;
    }
    void ramp(double seconds) override {
        ++ramps;
        ramp_total += seconds;
        clock += seconds * ramp_cost_scale;
    }
    double batch(int entry, int iters) override {
        const Script& sc = scripts[cur];
        batches.push_back(entry);
        if (entry < 0) {
            clock += sc.ref_ms * iters / 1000.0;
            return sc.ref_ms;
        }
        if ((size_t) entry < sc.refuse_batch.size() && sc.refuse_batch[(size_t) entry]) return -1.0;
        clock += sc.ms[(size_t) entry] * iters / 1000.0;
        return sc.ms[(size_t) entry];
    }
    void end() override { ++ends; }
};

AutotuneConfig test_cfg() {
    AutotuneConfig c;
    c.budget_s = 1000;
    c.warm_first_s = 1.0;
    c.warm_s = 0.1;
    return c;
}

}  // namespace

int main() {
    // ------------------------------------------------------------------------------------------------------------ switches
    {
        const auto off = AutotuneSwitches::from_env(env_of({}));
        CHECK(!off.on);
        CHECK(off.top_n == 16 && off.budget_s == 60.0 && off.max_bytes == (768ull << 20) && !off.splitk && off.margin_pct == 2.0);
        CHECK(off.note.empty());
        CHECK(!AutotuneSwitches::from_env(env_of({{"STRATA_HIPBLASLT_AUTOTUNE", "0"}})).on);
        CHECK(!AutotuneSwitches::from_env(env_of({{"STRATA_HIPBLASLT_AUTOTUNE", ""}})).on);
        CHECK(AutotuneSwitches::from_env(env_of({{"STRATA_HIPBLASLT_AUTOTUNE", "1"}})).on);
        CHECK(AutotuneSwitches::from_env(env_of({{"STRATA_HIPBLASLT_AUTOTUNE", "On"}})).on);
        const auto junk = AutotuneSwitches::from_env(env_of({{"STRATA_HIPBLASLT_AUTOTUNE", "maybe"}}));
        CHECK(!junk.on && has(junk.note, "not 0 or 1"));
        // every other knob alone does not switch it on
        CHECK(!AutotuneSwitches::from_env(env_of({{"STRATA_HIPBLASLT_AUTOTUNE_N", "8"}, {"STRATA_HIPBLASLT_AUTOTUNE_BUDGET_S", "5"}})).on);
        const auto k = AutotuneSwitches::from_env(env_of({{"STRATA_HIPBLASLT_AUTOTUNE", "1"},
                                                           {"STRATA_HIPBLASLT_AUTOTUNE_N", "8"},
                                                           {"STRATA_HIPBLASLT_AUTOTUNE_BUDGET_S", "12.5"},
                                                           {"STRATA_HIPBLASLT_AUTOTUNE_MAX_MIB", "2048"},
                                                           {"STRATA_HIPBLASLT_AUTOTUNE_MARGIN_PCT", "0"},
                                                           {"STRATA_HIPBLASLT_AUTOTUNE_SPLITK", "1"},
                                                           {"STRATA_HIPBLASLT_AUTOTUNE_SHAPES", "/x/shapes.txt"},
                                                           {"STRATA_HIPBLASLT_AUTOTUNE_CACHE", "off"}}));
        CHECK(k.top_n == 8 && k.budget_s == 12.5 && k.max_bytes == (2048ull << 20) && k.margin_pct == 0.0 && k.splitk && k.shapes_file == "/x/shapes.txt");
        CHECK(k.cache_disabled() && k.note.empty());
        const auto bad = AutotuneSwitches::from_env(env_of({{"STRATA_HIPBLASLT_AUTOTUNE_N", "0"}, {"STRATA_HIPBLASLT_AUTOTUNE_N", "99"}}));
        CHECK(bad.top_n == 16 && has(bad.note, "AUTOTUNE_N"));
        const auto bad2 = AutotuneSwitches::from_env(env_of({{"STRATA_HIPBLASLT_AUTOTUNE_BUDGET_S", "0"}}));
        CHECK(bad2.budget_s == 60.0 && has(bad2.note, "BUDGET_S"));
        const auto bad3 = AutotuneSwitches::from_env(env_of({{"STRATA_HIPBLASLT_AUTOTUNE_MARGIN_PCT", "-1"}}));
        CHECK(bad3.margin_pct == 2.0 && has(bad3.note, "MARGIN_PCT"));
        const auto bad4 = AutotuneSwitches::from_env(env_of({{"STRATA_HIPBLASLT_AUTOTUNE_MAX_MIB", "x"}}));
        CHECK(bad4.max_bytes == (768ull << 20) && has(bad4.note, "MAX_MIB"));
    }

    // ------------------------------------------------------------------------------------------------------------ shared timing helpers (one copy)
    {
        using namespace tune_logic;
        CHECK(median({}) == 0.0 && median({5.0, 1.0, 3.0}) == 3.0 && median({4.0, 1.0, 3.0, 2.0}) == 3.0);
        CHECK(!keeps_incumbent(1.0, 0.5, 0.0));              // margin 0 = the plain winner
        CHECK(keeps_incumbent(1.0, 0.99, 2.0));              // 1% faster, margin 2%: incumbent stays
        CHECK(!keeps_incumbent(1.0, 0.97, 2.0));
        CHECK(shuffled_order(8, 7, 0) == shuffled_order(8, 7, 0));
        CHECK(rotation_sets(100, 1000, 8, 0, 100000) == 8);
        CHECK(within_cap(10, 10) && !within_cap(11, 10));
    }

    // ------------------------------------------------------------------------------------------------------------ shape file, seeds, plan
    {
        std::vector<std::string> errs;
        const auto v = parse_shape_lines("# c\nbf16 2560 2560 2560 8192\n\nf16 128 2560 128 4096  # tail\nbf16 10 20 5 8\nfp8 1 2 3 4\nbf16 1 2 3\n", errs);
        CHECK(v.size() == 2);
        CHECK(errs.size() == 3);                                // ldy < n, bad dtype, missing column
        CHECK(v[0] == shape(InputType::bf16, 2560, 2560, 2560, 8192) && v[1].type == InputType::f16);

        const auto seeds = builtin_seed_shapes();
        CHECK(seeds.size() == 32);                              // 16 geometries x {8192, 32768}
        std::set<AutoShape> u(seeds.begin(), seeds.end());
        CHECK(u.size() == seeds.size());

        // rejected rows + seeds + file, deduped; seeds only where the table has no row at any T
        const AutoShape r1 = shape(InputType::bf16, 10240, 2560, 10240, 8192);   // also a seed
        const AutoShape r2 = shape(InputType::bf16, 2560, 2560, 2560, 4096);     // a rejected row at T 4096 (a seed has 8192 / 32768)
        const auto table_has = [](InputType t, int n, int k, int ldy) { return t == InputType::bf16 && n == 2560 && k == 2560 && ldy == 2560; };
        const AutotunePlan p = plan_shapes({r1, r2}, seeds, {r1}, table_has, false, 1ull << 40);
        CHECK(p.duplicates >= 2);                               // r1 from the file, r1 from the seeds
        // the (bf16 2560 2560 2560) seeds are NOT added (the table serves that shape family)
        size_t seed_2560 = 0;
        for (const auto& s : p.shapes)
            if (s.type == InputType::bf16 && s.n == 2560 && s.k == 2560 && s.ldy == 2560) ++seed_2560;
        CHECK(seed_2560 == 1);                                  // only the rejected row r2, no seed of that family
        CHECK(std::set<AutoShape>(p.shapes.begin(), p.shapes.end()).size() == p.shapes.size());
        for (size_t i = 1; i < p.shapes.size(); ++i) CHECK(p.shapes[i - 1].flops() >= p.shapes[i].flops());   // FLOPs descending
        // a table with a row for everything and no rejects: nothing to do
        const AutotunePlan none = plan_shapes({}, seeds, {}, [](InputType, int, int, int) { return true; }, false, 1ull << 40);
        CHECK(none.shapes.empty());
        // no table: all 32 seeds
        const AutotunePlan all = plan_shapes({}, seeds, {}, [](InputType, int, int, int) { return false; }, false, 1ull << 40);
        CHECK(all.shapes.size() == 32);
        // the memory cap: a shape over it is set aside, not dropped silently
        const AutotunePlan capped = plan_shapes({}, seeds, {}, {}, false, 768ull << 20);
        CHECK(capped.shapes.size() + capped.skipped_memory.size() == 32 && !capped.skipped_memory.empty());
        for (const auto& s : capped.shapes) CHECK(s.min_bytes() <= (768ull << 20));
        for (const auto& s : capped.skipped_memory) CHECK(s.min_bytes() > (768ull << 20));
        // HCD_EXACT pins the HC down shape
        const AutoShape hc = shape(InputType::bf16, 320, 10240, 320, 8192);
        CHECK(is_hcd_pinned(hc, true) && !is_hcd_pinned(hc, false));
        CHECK(!is_hcd_pinned(shape(InputType::bf16, 320, 10240, 320 + 64, 8192), true));
        CHECK(!is_hcd_pinned(shape(InputType::f16, 320, 10240, 320, 8192), true));
        const AutotunePlan pin = plan_shapes({hc}, seeds, {}, {}, true, 1ull << 40);
        CHECK(std::find(pin.shapes.begin(), pin.shapes.end(), hc) == pin.shapes.end() && pin.pinned.size() >= 2);   // the rejected row + the seeds of that shape
        const AutotunePlan unpin = plan_shapes({hc}, seeds, {}, {}, false, 1ull << 40);
        CHECK(std::find(unpin.shapes.begin(), unpin.shapes.end(), hc) != unpin.shapes.end() && unpin.pinned.empty());
    }

    // ------------------------------------------------------------------------------------------------------------ candidates: filter, GSU, accuracy, iterations
    {
        CHECK(solution_gsu("Cijk_Alik_Bljk_BBS_BH_MT96x96x32_GSU1_GSUC0_GSUWGMRR0_WGM8") == 1);
        CHECK(solution_gsu("..._GSU4_GSUC1_") == 4);
        CHECK(solution_gsu("..._GSUC0_GSUWGMRR0_") == -1);     // other tokens, no GSU value
        CHECK(solution_gsu("nothing here") == -1);
        CHECK(solution_gsu("GSU12") == 12);

        std::vector<RawCand> raw;
        const auto add = [&](int h, int id, bool st, bool sup, uint64_t ws, const std::string& name) {
            RawCand r;
            r.c = cand(h, id, ws, name);
            r.state_ok = st;
            r.supported = sup;
            raw.push_back(r);
        };
        add(0, 981, true, true, 0, "A_GSU1_x");
        add(1, 1046, false, true, 0, "B_GSU1");                 // library status failure
        add(2, 7, true, false, 0, "C_GSU1");                    // not supported at this T
        add(3, 8, true, true, 64u << 20, "D_GSU1");             // over the engine workspace
        add(4, 9, true, true, 0, "E_GSU2_y");                   // split-K
        add(5, 981, true, true, 0, "A_GSU1_x");                 // duplicate solution
        add(6, 11, true, true, 1024, "F_GSU1");
        CandFilterStats st;
        const auto out = filter_candidates(raw, 32u << 20, false, &st);
        CHECK(out.size() == 2 && out[0].solution_id == 981 && out[1].solution_id == 11);
        CHECK(st.dropped_state == 1 && st.dropped_unsupported == 1 && st.dropped_workspace == 1 && st.dropped_splitk == 1 && st.dropped_duplicate == 1);
        const auto sk = filter_candidates(raw, 32u << 20, true);
        CHECK(sk.size() == 3 && sk[1].solution_id == 9);        // SPLITK=1 lets GSU 2 through
        const auto bigws = filter_candidates(raw, 128u << 20, false);
        CHECK(bigws.size() == 3);                               // the workspace cap is the engine's, not a constant

        AutoErr e;
        e.launched = true;
        CHECK(accuracy_ok(e));
        e.rel_l2 = 1e-4;
        e.max_abs = 1e-2;
        CHECK(accuracy_ok(e));                                  // the tolerances are inclusive, as in the tuner
        e.rel_l2 = 1.01e-4;
        CHECK(!accuracy_ok(e));
        e.rel_l2 = 0;
        e.max_abs = 2e-2;
        CHECK(!accuracy_ok(e));
        e.max_abs = 0;
        e.finite = false;
        CHECK(!accuracy_ok(e));
        e.finite = true;
        e.padding_writes = 1;
        CHECK(!accuracy_ok(e));
        e.padding_writes = 0;
        e.launched = false;
        CHECK(!accuracy_ok(e));

        CHECK(choose_iters(10.0, 25.0, 3, 20) == 3);
        CHECK(choose_iters(0.5, 25.0, 3, 20) == 20);            // capped
        CHECK(choose_iters(2.0, 25.0, 3, 20) == 13);
        CHECK(choose_iters(0.0, 25.0, 3, 20) == 3);
    }

    // ------------------------------------------------------------------------------------------------------------ the loop with a fake library
    {
        const AutoShape s = shape(InputType::bf16, 10240, 2560, 10240, 8192);
        // the measured situation: heuristic#0 (981, slow) vs a clearly faster candidate
        Fake f;
        f.scripts[s].cands = {cand(0, 981), cand(1, 1046), cand(2, 1170), cand(3, 1171)};
        f.scripts[s].ms = {3.0, 2.0, 2.9, 2.5};
        f.scripts[s].ref_ms = 15.0;
        const auto now = [&] { return f.now(); };
        const AutotuneConfig cfg = test_cfg();
        std::vector<AutoResult> seen;
        const AutotuneRun run = run_autotune({s}, f, cfg, now, [&](const AutoResult& r) { seen.push_back(r); });
        CHECK(run.results.size() == 1 && seen.size() == 1);
        const AutoResult& r = run.results[0];
        CHECK(r.outcome == AutoOutcome::Tuned && r.cand == 1 && r.chosen.solution_id == 1046);
        CHECK(r.ms == 2.0 && r.ms_heur == 3.0 && r.ms_blas == 15.0 && r.incumbent == 0 && r.heuristic0_usable);
        CHECK(run.summary.tuned == 1 && run.summary.planned == 1 && run.summary.seconds > 0);
        CHECK(f.begins == 1 && f.ends == 1 && f.ramps == 1 && f.ramp_total == cfg.warm_first_s);   // the first shape ramps longer
        CHECK(has(autotune_decision_line(r, "tuned"), "-> solution 1046 (tuned) 2.0000 ms vs heuristic#0 3.0000 ms vs blas 15.0000 ms"));
        CHECK(has(autotune_decision_line(r, "tuned"), "bf16 N=10240 K=2560 ldy=10240 T=8192"));
        CHECK(autotune_covers(r.outcome));
    }
    {
        // the hard guard: a winner inside the margin leaves the heuristic result in place
        const AutoShape s = shape(InputType::bf16, 2560, 2560, 2560, 8192);
        Fake f;
        f.scripts[s].cands = {cand(0, 981), cand(1, 1046)};
        f.scripts[s].ms = {2.00, 1.97};                         // 1.5% faster, margin 2%
        const auto now = [&] { return f.now(); };
        AutotuneRun run = run_autotune({s}, f, test_cfg(), now);
        CHECK(run.results[0].outcome == AutoOutcome::KeptHeuristic && run.results[0].cand == 0 && run.results[0].chosen.solution_id == 981);
        CHECK(has(run.results[0].note, "margin"));
        CHECK(run.summary.kept == 1 && autotune_covers(run.results[0].outcome));
        // margin 0: the plain winner
        AutotuneConfig c0 = test_cfg();
        c0.margin_pct = 0.0;
        Fake f2 = f;
        f2.clock = 0;
        const auto now2 = [&] { return f2.now(); };
        run = run_autotune({s}, f2, c0, now2);
        CHECK(run.results[0].outcome == AutoOutcome::Tuned && run.results[0].chosen.solution_id == 1046);
        // an exact tie (same time): the incumbent, whatever the margin
        Fake f3 = f;
        f3.clock = 0;
        f3.scripts[s].ms = {2.0, 2.0};
        const auto now3 = [&] { return f3.now(); };
        run = run_autotune({s}, f3, c0, now3);
        CHECK(run.results[0].outcome == AutoOutcome::KeptHeuristic && run.results[0].chosen.solution_id == 981);
        // the incumbent already the fastest
        Fake f4 = f;
        f4.clock = 0;
        f4.scripts[s].ms = {1.0, 2.0};
        const auto now4 = [&] { return f4.now(); };
        run = run_autotune({s}, f4, test_cfg(), now4);
        CHECK(run.results[0].outcome == AutoOutcome::KeptHeuristic && run.results[0].note.empty());
    }
    {
        // the accuracy gate: a fast candidate with a bad result never wins
        const AutoShape s = shape(InputType::bf16, 10240, 320, 10240, 8192);
        Fake f;
        f.scripts[s].cands = {cand(0, 981), cand(1, 1046), cand(2, 1170)};
        f.scripts[s].ms = {3.0, 0.5, 2.0};
        f.scripts[s].rel = {0.0, 5e-3, 1e-6};
        const auto now = [&] { return f.now(); };
        const AutotuneRun run = run_autotune({s}, f, test_cfg(), now);
        CHECK(run.results[0].outcome == AutoOutcome::Tuned && run.results[0].chosen.solution_id == 1170);
        CHECK(run.results[0].accuracy_rejected == 1 && run.results[0].checked == 3 && run.results[0].rel_l2 == 1e-6);
        // heuristic#0 itself failing the gate: it is not the incumbent, the next passing candidate is, and nothing is "tuned" away from a bad floor
        Fake g;
        g.scripts[s] = f.scripts[s];
        g.scripts[s].rel = {1.0, 0.0, 0.0};
        g.scripts[s].ms = {1.0, 2.0, 1.0};
        const auto nowg = [&] { return g.now(); };
        const AutotuneRun rg = run_autotune({s}, g, test_cfg(), nowg);
        CHECK(!rg.results[0].heuristic0_usable && rg.results[0].incumbent == 1);
        CHECK(rg.results[0].outcome == AutoOutcome::Tuned && rg.results[0].chosen.solution_id == 1170);
        // every candidate failing the gate: nothing covered, the previous policy stays
        Fake h;
        h.scripts[s] = f.scripts[s];
        h.scripts[s].rel = {1.0, 1.0, 1.0};
        const auto nowh = [&] { return h.now(); };
        const AutotuneRun rh = run_autotune({s}, h, test_cfg(), nowh);
        CHECK(rh.results[0].outcome == AutoOutcome::AllFailed && !autotune_covers(rh.results[0].outcome) && rh.summary.no_result == 1);
        CHECK(has(autotune_decision_line(rh.results[0], "x"), "not covered (all_failed"));
    }
    {
        // a refused heuristic#0: the floor is the reference algorithm
        const AutoShape s = shape(InputType::f16, 512, 2560, 512, 8192);
        Fake f;
        f.scripts[s].cands = {cand(0, 981), cand(1, 1046)};
        f.scripts[s].ms = {1.0, 4.0};
        f.scripts[s].refuse_batch = {true, false};
        f.scripts[s].ref_ms = 5.0;
        const auto now = [&] { return f.now(); };
        AutotuneRun run = run_autotune({s}, f, test_cfg(), now);
        CHECK(run.results[0].outcome == AutoOutcome::Tuned && run.results[0].chosen.solution_id == 1046);   // 4.0 beats blas 5.0 by more than 2%
        Fake g;
        g.scripts[s] = f.scripts[s];
        g.scripts[s].ref_ms = 4.05;                                          // within the margin of the reference: nothing is changed
        const auto nowg = [&] { return g.now(); };
        run = run_autotune({s}, g, test_cfg(), nowg);
        CHECK(run.results[0].outcome == AutoOutcome::NoWin && !autotune_covers(run.results[0].outcome));
        // every candidate refusing: not covered
        Fake h;
        h.scripts[s] = f.scripts[s];
        h.scripts[s].refuse_batch = {true, true};
        const auto nowh = [&] { return h.now(); };
        run = run_autotune({s}, h, test_cfg(), nowh);
        CHECK(run.results[0].outcome == AutoOutcome::AllFailed);
    }
    {
        // library trouble and memory: no result, no timing, the backend is closed
        const AutoShape a = shape(InputType::bf16, 128, 2560, 128, 8192);
        const AutoShape b = shape(InputType::bf16, 512, 2560, 512, 8192);
        const AutoShape c = shape(InputType::bf16, 4, 10240, 4, 8192);
        Fake f;
        f.scripts[a].query_fail = true;
        f.scripts[b].cands = {cand(0, 1)};
        f.scripts[b].ms = {1.0};
        f.scripts[b].begin_fail = true;
        f.scripts[c].cands = {};
        const auto now = [&] { return f.now(); };
        const AutotuneRun run = run_autotune({a, b, c}, f, test_cfg(), now);
        CHECK(run.results[0].outcome == AutoOutcome::NoCandidates && has(run.results[0].note, "scripted failure"));
        CHECK(run.results[1].outcome == AutoOutcome::Skipped && has(run.results[1].note, "memory"));
        CHECK(run.results[2].outcome == AutoOutcome::NoCandidates);
        CHECK(f.begins == 1 && f.ends == 0 + 0 && f.ramps == 0);   // begin failed: end() is not owed; no ramp for the other two
        CHECK(run.summary.no_result == 3);
    }
    {
        // the time budget: shapes run in order until it is used up, the rest is BudgetCut and untouched
        std::vector<AutoShape> shapes;
        Fake f;
        for (int i = 0; i < 6; ++i) {
            const AutoShape s = shape(InputType::bf16, 1000 + i, 2560, 1000 + i, 8192);
            shapes.push_back(s);
            f.scripts[s].cands = {cand(0, 1), cand(1, 2)};
            f.scripts[s].ms = {200.0, 100.0};                    // ms per call: slow on purpose
            f.scripts[s].ref_ms = 300.0;
        }
        AutotuneConfig cfg = test_cfg();
        cfg.budget_s = 3.0;
        f.ramp_cost_scale = 1.0;
        const auto now = [&] { return f.now(); };
        const AutotuneRun run = run_autotune(shapes, f, cfg, now);
        int tuned = 0, cut = 0;
        for (const auto& r : run.results) {
            tuned += r.outcome == AutoOutcome::Tuned ? 1 : 0;
            cut += r.outcome == AutoOutcome::BudgetCut ? 1 : 0;
        }
        CHECK(tuned >= 1 && cut >= 1 && tuned + cut == 6);
        CHECK(run.summary.budget_cut == cut && run.summary.tuned == tuned);
        // the shapes run before the cut are all at the front, and the cut ones never reached the backend
        bool seen_cut = false, order_ok = true;
        for (const auto& r : run.results) {
            if (r.outcome == AutoOutcome::BudgetCut) seen_cut = true;
            else if (seen_cut) order_ok = false;
        }
        CHECK(order_ok);
        CHECK(f.begins <= tuned + 1);                            // at most the one shape cut mid-way began
        CHECK(run.summary.seconds < cfg.budget_s + 6.0);         // the overrun is bounded by one shape
        // a tight budget with the clock already past the deadline at the start: nothing runs
        Fake g;
        g.scripts = f.scripts;
        g.clock = 0;
        AutotuneConfig zero = test_cfg();
        zero.budget_s = 1e-9;
        const auto nowg = [&] { return g.now(); };
        const AutotuneRun rz = run_autotune(shapes, g, zero, nowg);
        int tz = 0;
        for (const auto& r : rz.results) tz += r.outcome == AutoOutcome::BudgetCut ? 1 : 0;
        CHECK(tz >= 5);                                          // the first shape may start (the clock has not moved), the rest are cut
        CHECK(g.begins <= 1);
        // a shape cut after its accuracy gate but before its timing is discarded, never half-measured
        Fake h;
        const AutoShape s0 = shape(InputType::bf16, 77, 2560, 77, 8192);
        h.scripts[s0].cands = {cand(0, 1), cand(1, 2)};
        h.scripts[s0].ms = {2.0, 1.0};
        AutotuneConfig tight = test_cfg();
        tight.budget_s = 0.011;                                  // begin() costs 0.01 s, check() 0.002 s each: past the deadline after the gate
        const auto nowh = [&] { return h.now(); };
        const AutotuneRun rh = run_autotune({s0}, h, tight, nowh);
        CHECK(rh.results[0].outcome == AutoOutcome::BudgetCut && !autotune_covers(rh.results[0].outcome) && h.ramps == 0);
    }
    {
        // successive halving keeps the incumbent and the best ones; more candidates than halve_keep
        const AutoShape s = shape(InputType::bf16, 10240, 2560, 10240, 4096);
        Fake f;
        for (int i = 0; i < 12; ++i) f.scripts[s].cands.push_back(cand(i, 100 + i));
        f.scripts[s].ms = {9.0, 8, 7, 6, 5, 4, 3, 2, 1, 10, 11, 12};   // the incumbent (index 0) is slow but must stay alive
        const auto now = [&] { return f.now(); };
        AutotuneConfig cfg = test_cfg();
        cfg.halve_keep = 4;
        const AutotuneRun run = run_autotune({s}, f, cfg, now);
        CHECK(run.results[0].outcome == AutoOutcome::Tuned && run.results[0].chosen.solution_id == 108 && run.results[0].ms_heur == 9.0);
        CHECK(run.results[0].timed == 5);                        // best 4 + the incumbent
    }
    {
        // the loop is deterministic: the same script gives the same order of timed entries
        const AutoShape s = shape(InputType::bf16, 10240, 2560, 10240, 8192);
        Fake a, b;
        for (Fake* f : {&a, &b}) {
            f->scripts[s].cands = {cand(0, 1), cand(1, 2), cand(2, 3)};
            f->scripts[s].ms = {3, 2, 1};
        }
        const auto na = [&] { return a.now(); };
        const auto nb = [&] { return b.now(); };
        run_autotune({s}, a, test_cfg(), na);
        run_autotune({s}, b, test_cfg(), nb);
        CHECK(a.batches == b.batches && !a.batches.empty());
    }

    // ------------------------------------------------------------------------------------------------------------ T3 interplay
    {
        Switches sw;
        sw.strict2 = true;
        sw.strict = true;
        TableReport rep;
        rep.rows = 10;
        rep.applied = 6;
        rep.unsupported = 3;
        rep.kernel_mismatch = 1;
        rep.rejected_first.push_back({TuningRow{}, RowOutcome::Unsupported});
        // no coverage = decide_strict
        CHECK(decide_strict_autotune(sw, rep, 0).stop && decide_strict_autotune(sw, rep, 0).message == decide_strict(sw, rep).message);
        // some covered: STRICT=2 still refuses (rejected rows are left)
        const auto part = decide_strict_autotune(sw, rep, 3);
        CHECK(part.stop && has(part.message, "still rejected after STRATA_HIPBLASLT_AUTOTUNE covered 3") && has(part.message, "1 of 10"));
        // all covered: STRICT=2 starts
        CHECK(!decide_strict_autotune(sw, rep, 4).stop);
        CHECK(!decide_strict_autotune(sw, rep, 99).stop);       // more than rejected is clamped
        // MIN_APPLIED counts applied + covered
        Switches mp;
        mp.min_applied_pct = 90;
        CHECK(decide_strict_autotune(mp, rep, 0).stop);
        CHECK(decide_strict_autotune(mp, rep, 2).stop);         // (6+2)/10 < 90%
        CHECK(!decide_strict_autotune(mp, rep, 3).stop);        // 9/10
        CHECK(has(decide_strict_autotune(mp, rep, 2).message, "autotuned"));
        // the report without rejects is untouched
        TableReport clean;
        clean.rows = 4;
        clean.applied = 4;
        CHECK(!decide_strict_autotune(sw, clean, 0).stop && !decide_strict_autotune(sw, clean, 5).stop);

        // coverage is per shape: only rows whose shape has a covering outcome
        const AutoShape a = shape(InputType::bf16, 10240, 2560, 10240, 8192), b = shape(InputType::bf16, 128, 2560, 128, 8192),
                        c = shape(InputType::bf16, 4, 10240, 4, 8192), pin = shape(InputType::bf16, 320, 10240, 320, 8192);
        std::vector<AutoResult> res(3);
        res[0].shape = a;
        res[0].outcome = AutoOutcome::Tuned;
        res[1].shape = b;
        res[1].outcome = AutoOutcome::KeptHeuristic;
        res[2].shape = c;
        res[2].outcome = AutoOutcome::BudgetCut;
        CHECK(count_covered_rows({a, b, c, pin}, res) == 2);     // c was cut, pin was never planned (HCD_EXACT)
        res[2].outcome = AutoOutcome::Cached;
        CHECK(count_covered_rows({a, b, c, pin}, res) == 3);
        res[0].outcome = AutoOutcome::NoWin;
        CHECK(count_covered_rows({a, b, c, pin}, res) == 2);
    }
    {
        // census: the autotuned column appears only when used, the legacy line is byte-identical otherwise
        Census c;
        c.record(InputType::bf16, 10, 20, 10, 8192, Served::Table);
        c.record(InputType::bf16, 10, 20, 10, 8192, Served::Fallback);
        const std::string legacy = c.lines()[0];
        CHECK(legacy == "census dtype=bf16 N=10 K=20 ldy=10 launches=2 table=1 heuristic=0 fallback=1 T=8192..8192");
        c.record(InputType::bf16, 10, 20, 10, 4096, Served::Autotuned);
        const std::string with = c.lines()[0];
        CHECK(has(with, "fallback=1 autotuned=1 T=4096..8192"));
        CHECK(std::string(served_name(Served::Autotuned)) == "autotuned");
        CHECK(c.shapes_served() == 0);                           // one launch fell back
        Census d;
        d.record(InputType::bf16, 10, 20, 10, 4096, Served::Autotuned);
        CHECK(d.shapes_served() == 1);                           // an autotuned launch is served by hipBLASLt
    }
    {
        // lookup by the nearest T bucket, as the table does
        AutoLookup<int> lk;
        CHECK(lk.empty() && lk.closest(InputType::bf16, 1, 2, 3, 4) == nullptr);
        lk.put(shape(InputType::bf16, 128, 2560, 128, 4096), 1);
        lk.put(shape(InputType::bf16, 128, 2560, 128, 8192), 2);
        lk.put(shape(InputType::f16, 128, 2560, 128, 8192), 3);
        CHECK(*lk.closest(InputType::bf16, 128, 2560, 128, 5000) == 1);
        CHECK(*lk.closest(InputType::bf16, 128, 2560, 128, 7000) == 2);
        CHECK(*lk.closest(InputType::bf16, 128, 2560, 128, 6144) == 1);     // a tie: the lower bucket
        CHECK(*lk.closest(InputType::f16, 128, 2560, 128, 1) == 3);
        CHECK(lk.closest(InputType::bf16, 128, 2560, 256, 8192) == nullptr);
        CHECK(lk.size() == 3);
    }

    // ------------------------------------------------------------------------------------------------------------ cache file: name, key, round trip, safety
    {
        CacheKey key;
        key.arch = "gfx1100";
        key.version = 100500;
        key.cat_bf16 = 0x1111222233334444ull;
        key.cat_f16 = 0x5555666677778888ull;
        const std::string name = autotune_cache_file_name(key);
        CHECK(name.rfind("hipblaslt-autotune-gfx1100-100500-", 0) == 0 && name.size() > 20 && name.substr(name.size() - 4) == ".txt");
        TableName tn;
        CHECK(!parse_table_name(name, tn));                      // never looks like a shipped table
        CacheKey k2 = key;
        k2.cat_f16 ^= 1;
        CHECK(autotune_cache_file_name(k2) != name);             // another catalog: another file
        k2 = key;
        k2.version = 100401;
        CHECK(autotune_cache_file_name(k2) != name);
        k2 = key;
        k2.arch = "gfx1101";
        CHECK(autotune_cache_file_name(k2) != name);
        k2 = key;
        k2.splitk = true;
        CHECK(autotune_cache_file_name(k2) != name && has(autotune_cache_file_name(k2), "-sk.txt"));
        CHECK(combined_catalog_hash(1, 2) != combined_catalog_hash(2, 1));

        // folder rules
        AutotuneSwitches sw;
        CHECK(autotune_cache_dir(sw, env_of({{"XDG_CACHE_HOME", "/xdg"}, {"HOME", "/h"}})) == "/xdg/strata");
        CHECK(autotune_cache_dir(sw, env_of({{"HOME", "/h"}})) == "/h/.cache/strata");
        CHECK(autotune_cache_dir(sw, env_of({{"LOCALAPPDATA", "C:/L"}})) == "C:/L/strata");
        CHECK(autotune_cache_dir(sw, env_of({})).empty());
        sw.cache = "/own";
        CHECK(autotune_cache_dir(sw, env_of({{"XDG_CACHE_HOME", "/xdg"}})) == "/own");
        sw.cache = "off";
        CHECK(autotune_cache_dir(sw, env_of({{"XDG_CACHE_HOME", "/xdg"}})).empty());

        // write / read round trip
        std::vector<AutoResult> res(3);
        res[0].shape = shape(InputType::bf16, 10240, 2560, 10240, 8192);
        res[0].outcome = AutoOutcome::Tuned;
        res[0].chosen = cand(1, 1046, 4096);
        res[0].ms = 2.5;
        res[0].ms_heur = 3.1;
        res[0].ms_blas = 14.9;
        res[1].shape = shape(InputType::f16, 512, 2560, 512, 4096);
        res[1].outcome = AutoOutcome::KeptHeuristic;
        res[1].chosen = cand(0, 981);
        res[1].ms = res[1].ms_heur = 0.2;
        res[2].shape = shape(InputType::bf16, 4, 10240, 4, 8192);
        res[2].outcome = AutoOutcome::BudgetCut;                 // never written
        AutotuneConfig cfg = test_cfg();
        const auto rows = cache_rows_from(res);
        CHECK(rows.size() == 2);
        const std::string text = format_cache(key, cfg, rows);
        CHECK(text.rfind("STRATA_HIPBLASLT_TUNING_V3 gfx1100 100500 cat_bf16=1111222233334444 cat_f16=5555666677778888\n", 0) == 0);
        CHECK(has(text, "# autotune-cache v1 splitk=0 n=16"));
        std::vector<CacheRow> back;
        std::string why;
        CHECK(parse_cache(text, key, back, why));
        CHECK(back.size() == 2);
        // sorted by shape; fields equal
        for (const auto& r : rows) {
            bool found = false;
            for (const auto& b : back)
                if (b.shape == r.shape) {
                    found = true;
                    CHECK(b.solution_id == r.solution_id && b.ws_bytes == r.ws_bytes && b.sol_hash == r.sol_hash && b.kern_hash == r.kern_hash && b.kept == r.kept);
                }
            CHECK(found);
        }
        CHECK(has(text, "outcome=kept") && has(text, "outcome=tuned"));

        // the V3 table loader reads the same text (it can be used as STRATA_HIPBLASLT_TUNING)
        TempDir dir;
        const fs::path file = dir.path / name;
        std::string err;
        CHECK(write_cache_file(file.string(), text, "", err));
        CHECK(fs::exists(file) && !fs::exists(file.string() + ".tmp"));
        TuningTable table;
        CHECK(table.load(file.string(), "gfx1100", 100500, err, false));
        CHECK(table.rows().size() == 2 && table.format_version() == 3 && table.catalog_fingerprint(InputType::bf16) == key.cat_bf16 &&
              table.catalog_fingerprint(InputType::f16) == key.cat_f16);
        const TuningRow* row = table.closest(InputType::bf16, 10240, 2560, 10240, 8192);
        CHECK(row != nullptr && row->solution_id == 1046 && row->sol_hash == fnv1a64("sol1046") && row->has_names);

        // reading the file back from disk
        {
            std::ifstream in(file, std::ios::binary);
            const std::string disk((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            CHECK(disk == text && parse_cache(disk, key, back, why));
        }

        // refusals: another build never reads the file
        CacheKey o = key;
        o.cat_bf16 ^= 1;
        CHECK(!parse_cache(text, o, back, why) && has(why, "catalog fingerprint") && back.empty());
        o = key;
        o.cat_f16 ^= 1;
        CHECK(!parse_cache(text, o, back, why) && has(why, "catalog fingerprint"));
        o = key;
        o.version = 100401;
        CHECK(!parse_cache(text, o, back, why) && has(why, "gfx1100-hipblaslt-100500"));
        o = key;
        o.arch = "gfx1101";
        CHECK(!parse_cache(text, o, back, why) && has(why, "gfx1101"));
        o = key;
        o.splitk = true;
        CHECK(!parse_cache(text, o, back, why) && has(why, "splitk=0"));
        // a plain shipped-style V3 table is not an autotune cache
        std::string shipped = text;
        const auto marker = shipped.find("# autotune-cache");
        shipped.erase(marker, shipped.find('\n', marker) - marker + 1);
        CHECK(!parse_cache(shipped, key, back, why) && has(why, "not an autotune cache") && back.empty());
        CHECK(!parse_cache("STRATA_HIPBLASLT_TUNING_V1 gfx1100 100500\nbf16 1 2 3 4 5\n", key, back, why));
        CHECK(!parse_cache("", key, back, why));
        // a corrupt row refuses the whole file (nothing half trusted)
        std::string bad = text + "bf16 10 20 30 40 7 100 nothex 0000000000000000\n";
        CHECK(!parse_cache(bad, key, back, why) && has(why, "bad cache row") && back.empty());
        std::string bad2 = text + "bf16 100 20 30 40 7 100 0000000000000001 0000000000000001\n";   // ldy < n
        CHECK(!parse_cache(bad2, key, back, why));
        // CRLF is fine
        std::string crlf;
        for (char ch : text) {
            if (ch == '\n') crlf += '\r';
            crlf += ch;
        }
        CHECK(parse_cache(crlf, key, back, why) && back.size() == 2);

        // merge: this run's rows replace the same shape, the others stay
        std::vector<CacheRow> fresh = cache_rows_from({res[0]});
        fresh[0].solution_id = 2000;
        const auto merged = merge_cache_rows(back, fresh);
        CHECK(merged.size() == 2);
        for (const auto& m : merged)
            if (m.shape == res[0].shape) CHECK(m.solution_id == 2000);
            else CHECK(m.shape == res[1].shape);

        // never overwrite a shipped table: the file name rule and the path rule
        std::string r2;
        CHECK(!cache_target_ok((dir.path / "gfx1100-hipblaslt-100500.txt").string(), "", r2) && has(r2, "not hipblaslt-autotune"));
        CHECK(!cache_target_ok((dir.path / "table.txt").string(), "", r2));
        CHECK(cache_target_ok(file.string(), "", r2));
        CHECK(!cache_target_ok(file.string(), file.string(), r2) && has(r2, "overwrite the loaded tuning table"));
        CHECK(!cache_target_ok(file.string(), (dir.path / "." / name).string(), r2));         // the same file by another spelling
        CHECK(cache_target_ok(file.string(), (dir.path / "gfx1100-hipblaslt-100500.txt").string(), r2));
        // a write that is refused leaves the file system alone
        const fs::path table_file = dir.path / "gfx1100-hipblaslt-100500.txt";
        { std::ofstream t(table_file); t << "shipped\n"; }
        CHECK(!write_cache_file(table_file.string(), "x", "", err));
        {
            std::ifstream tin(table_file);
            std::string line;
            std::getline(tin, line);
            CHECK(line == "shipped");
        }
        // a second write replaces the first atomically (rename), no .tmp left
        CHECK(write_cache_file(file.string(), format_cache(key, cfg, merged), "", err));
        CHECK(parse_cache(format_cache(key, cfg, merged), key, back, why) && !fs::exists(file.string() + ".tmp"));
        // a folder that cannot be made: an error, not a crash
        CHECK(!write_cache_file((table_file / "sub" / name).string(), "x", "", err));
    }

    std::printf("hipblaslt_autotune_test: %d checks, %d failed\n", g_total, g_fails);
    return g_fails == 0 ? 0 : 1;
}
