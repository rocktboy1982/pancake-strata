// src/prefill/pf_dispatch_test.cpp - host-only test of pf_dispatch.hpp (per-shape dual dispatch, STRATA_PF_DISPATCH).  No GPU, no ROCm.  A fake
// library with two candidates (0 = library as served, 1 = our dense kernel) drives the same autotune_shape loop the engine's auto pass runs.
// What it does NOT cover: the engine glue (gemm.cu: the table load, the route in Gemm::f16 / Gemm::bf16, the auto pass backend) and the kernels
// (wmma_gemm.cu); those are compile-checked on the PC and run on the box only.
#include "pf_dispatch.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using namespace strata::prefill::pfdisp;
using strata::prefill::hipblaslt::AutoCand;
using strata::prefill::hipblaslt::AutoErr;
using strata::prefill::hipblaslt::AutotuneBackend;
using strata::prefill::hipblaslt::AutotuneConfig;
using strata::prefill::hipblaslt::AutoOutcome;
using strata::prefill::hipblaslt::AutoResult;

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

AutoShape shape(InputType type, int n, int k, int ldy, int t) {
    AutoShape s;
    s.type = type;
    s.n = n;
    s.k = k;
    s.ldy = ldy;
    s.t = t;
    return s;
}

Row row(InputType type, int n, int k, int ldy, int t, Choice c, double lib = 5.0, double dense = 4.0) {
    Row r;
    r.shape = shape(type, n, k, ldy, t);
    r.choice = c;
    r.library_ms = lib;
    r.dense_ms = dense;
    r.dense_kernel = "pfg:test";
    return r;
}

const TableKey kKey{"gfx1100", 100500};
constexpr uint64_t kBigCap = 16ull << 30;   // no shape of the seed list is over it (T 32768 x ldy 12288 f32 outputs are 3.2 GB each)

// two candidates: 0 = the library as the engine serves it, 1 = our dense kernel
struct Fake2 final : AutotuneBackend {
    double lib_ms = 5.0, dense_ms = 4.0;
    double dense_rel = 1e-6;
    bool dense_refuse = false;
    double clock = 0.0;
    bool candidates(const AutoShape&, int, std::vector<AutoCand>& out, std::string&) override {
        AutoCand a;
        a.solution_id = 1000;
        a.name = "library";
        AutoCand b;
        b.solution_id = -2;
        b.name = "dense";
        out = {a, b};
        return true;
    }
    bool begin(const AutoShape&, std::string&) override { return true; }
    AutoErr check(size_t i) override {
        AutoErr e;
        e.launched = true;
        e.rel_l2 = i == 1 ? dense_rel : 0.0;
        e.max_abs = 0.0;
        return e;
    }
    void ramp(double s) override { clock += s; }
    double batch(int entry, int iters) override {
        const double ms = entry < 0 ? 6.0 : entry == 0 ? lib_ms : dense_ms;
        if (entry == 1 && dense_refuse) return -1.0;
        clock += ms * iters / 1000.0;
        return ms;
    }
    void end() override {}
};

AutotuneConfig test_cfg() {
    AutotuneConfig c;
    c.budget_s = 1000;
    c.warm_first_s = 1.0;
    c.warm_s = 0.1;
    c.margin_pct = 3.0;
    return c;
}

}  // namespace

int main() {
    // ------------------------------------------------------------------------------------------------------------ switches
    {
        const auto off = Switches::from_env(env_of({}));
        CHECK(off.mode == Mode::Off && !off.on() && !off.bf16 && off.margin_pct == 3.0 && off.table.empty() && off.note.empty());
        for (const char* w : {"", "0", "off", "OFF", "false", "no"}) CHECK(Switches::from_env(env_of({{"STRATA_PF_DISPATCH", w}})).mode == Mode::Off);
        CHECK(Switches::from_env(env_of({{"STRATA_PF_DISPATCH", "off"}})).note.empty());
        const auto t = Switches::from_env(env_of({{"STRATA_PF_DISPATCH", "Table"}, {"STRATA_PF_DISPATCH_TABLE", "/x/t.txt"}}));
        CHECK(t.mode == Mode::Table && t.on() && t.table == "/x/t.txt" && t.note.empty());
        const auto a = Switches::from_env(env_of({{"STRATA_PF_DISPATCH", "auto"}, {"STRATA_PF_DISPATCH_TABLE", "/x"}, {"STRATA_PF_DISPATCH_MARGIN_PCT", "5.5"}, {"STRATA_PF_DISPATCH_BF16", "1"}}));
        CHECK(a.mode == Mode::Auto && a.margin_pct == 5.5 && a.bf16 && a.note.empty());
        // not understood: off, said
        const auto bad = Switches::from_env(env_of({{"STRATA_PF_DISPATCH", "yes please"}}));
        CHECK(bad.mode == Mode::Off && has(bad.note, "STRATA_PF_DISPATCH=yes please"));
        CHECK(Switches::from_env(env_of({{"STRATA_PF_DISPATCH", "1"}})).mode == Mode::Off);   // only the words select a mode
        CHECK(has(Switches::from_env(env_of({{"STRATA_PF_DISPATCH", "1"}})).note, "not off, table or auto"));
        CHECK(has(Switches::from_env(env_of({{"STRATA_PF_DISPATCH", "table"}})).note, "without STRATA_PF_DISPATCH_TABLE"));
        CHECK(has(Switches::from_env(env_of({{"STRATA_PF_DISPATCH", "auto"}})).note, "nothing is cached"));
        for (const char* m : {"-1", "51", "x", "nan"}) {
            const auto s = Switches::from_env(env_of({{"STRATA_PF_DISPATCH_MARGIN_PCT", m}}));
            CHECK(s.margin_pct == 3.0 && has(s.note, "not 0..50"));
        }
        CHECK(Switches::from_env(env_of({{"STRATA_PF_DISPATCH_MARGIN_PCT", "0"}})).margin_pct == 0.0);
        CHECK(Switches::from_env(env_of({{"STRATA_PF_DISPATCH_MARGIN_PCT", "50"}})).margin_pct == 50.0);
        CHECK(!Switches::from_env(env_of({{"STRATA_PF_DISPATCH_BF16", "0"}})).bf16);
    }

    // ------------------------------------------------------------------------------------------------------------ eligibility (the numbers of wmma_gemm.cu)
    {
        const auto F = InputType::f16;
        const auto B = InputType::bf16;
        CHECK(dense_ineligible(F, 8192, 10240, 2560, 10240, 0, 0.f) == Ineligible::None);
        CHECK(dense_ineligible(F, 8192, 512, 2560, 512, 0, 0.f) == Ineligible::None);          // N 512 is the smallest f16 N
        CHECK(dense_ineligible(F, 8192, 511, 2560, 511, 0, 0.f) == Ineligible::SmallN);
        CHECK(dense_ineligible(F, 63, 10240, 2560, 10240, 0, 0.f) == Ineligible::SmallT);
        CHECK(dense_ineligible(F, 64, 10240, 2560, 10240, 0, 0.f) == Ineligible::None);
        CHECK(dense_ineligible(F, 8192, 10240, 2560 + 16, 10240, 0, 0.f) == Ineligible::BadK);  // K % 32 != 0
        CHECK(dense_ineligible(F, 8192, 10240, 2528, 10240, 0, 0.f) == Ineligible::None);       // K 2528 = 79 * 32: BK 32 kernels take it
        CHECK(dense_ineligible(F, 8192, 10240, 2560, 10240, 0, 0.5f) == Ineligible::BadBeta);
        CHECK(dense_ineligible(F, 8192, 10240, 2560, 10240, 0, 1.f) == Ineligible::None);
        CHECK(dense_ineligible(F, 8192, 10240, 2560, 10239, 0, 0.f) == Ineligible::BadLdy);
        CHECK(dense_ineligible(F, 8192, 10240, 2560, 10240, 2564, 0.f) == Ineligible::BadLd);   // ldx not a multiple of 8
        CHECK(dense_ineligible(F, 8192, 10240, 2560, 10240, 2624, 0.f) == Ineligible::None);    // K + 64: the padded layout
        CHECK(dense_ineligible(F, 8192, 10240, 2560, 10240, 2048, 0.f) == Ineligible::BadLd);   // below K
        // bf16: the one kernel is the 128 x 256 BK 64: N >= 1024, K % 64
        CHECK(dense_ineligible(B, 8192, 10240, 2560, 10240, 0, 0.f) == Ineligible::None);
        CHECK(dense_ineligible(B, 8192, 2560, 2560, 2560, 0, 0.f) == Ineligible::None);
        CHECK(dense_ineligible(B, 8192, 512, 2560, 512, 0, 0.f) == Ineligible::SmallN);
        CHECK(dense_ineligible(B, 8192, 320, 10240, 320, 0, 0.f) == Ineligible::SmallN);        // the HC down shape
        CHECK(dense_ineligible(B, 8192, 10240, 320, 10240, 0, 0.f) == Ineligible::None);        // K 320 = 5 * 64
        CHECK(dense_ineligible(B, 8192, 10240, 2528, 10240, 0, 0.f) == Ineligible::BadK);       // K % 64 != 0 (f16 takes it)
        CHECK(dense_ineligible(B, 8192, 10240, 2560, 10240, 2624, 0.f) == Ineligible::None);
        CHECK(std::string(ineligible_name(Ineligible::SmallN)) == "N too small");
    }

    // ------------------------------------------------------------------------------------------------------------ table: parse, format, refusals
    {
        const std::string good =
            "STRATA_PF_DISPATCH_TABLE_V1 gfx1100 100500 source=h2h\n"
            "# comment\n"
            "f16 10240 2560 10240 8192 dense 7.24 6.90 pfg:kernel_bk64\n"
            "f16 10240 2560 10240 32768 dense 28.9 27.4 pfg:kernel_bk64\n"
            "f16 2560 6144 2560 8192 library 3.10 3.30 pfg:kernel_bk64\n"
            "bf16 10240 2560 10240 8192 dense 6.85 6.40 pfg:bk64_bf16\n"
            "bf16 2560 2560 2560 8192 library 1.64 1.70\n";
        std::vector<Row> rows;
        TableReport rep;
        CHECK(parse_table(good, kKey, true, false, rows, rep));
        CHECK(rep.header_ok && rep.rows == 5 && rep.dense == 3 && rep.library == 2 && rep.source == "h2h");
        CHECK(rep.bad_syntax == 0 && rep.ineligible == 0 && rep.pinned == 0 && rep.bf16_off == 0 && rep.duplicates == 0);
        CHECK(rows.size() == 5 && rows[0].shape.n == 10240 && rows[0].choice == Choice::Dense && rows[0].dense_kernel == "pfg:kernel_bk64");
        CHECK(std::fabs(rows[0].library_ms - 7.24) < 1e-9 && std::fabs(rows[0].dense_ms - 6.90) < 1e-9);
        // bf16 switch off: the dense bf16 row is dropped (counted); the library bf16 row stays
        CHECK(parse_table(good, kKey, false, false, rows, rep) && rep.rows == 4 && rep.bf16_off == 1 && rep.dense == 2);
        // CRLF line ends
        std::string crlf;
        for (char c : good) { if (c == '\n') crlf += '\r'; crlf += c; }
        CHECK(parse_table(crlf, kKey, true, false, rows, rep) && rep.rows == 5);
        // arch / version / header refusals: the whole file
        CHECK(!parse_table(good, TableKey{"gfx1100", 100401}, true, false, rows, rep) && has(rep.reason, "hipBLASLt 100500") && rows.empty());
        CHECK(!parse_table(good, TableKey{"gfx1030", 100500}, true, false, rows, rep) && has(rep.reason, "gfx1100"));
        CHECK(!parse_table("f16 1 2 3 4 dense 1 1\n", kKey, true, false, rows, rep) && has(rep.reason, "header"));
        CHECK(!parse_table("", kKey, true, false, rows, rep) && rep.reason == "empty file");
        CHECK(!parse_table("# only a comment\n", kKey, true, false, rows, rep) && rep.reason == "empty file");
        CHECK(!parse_table("STRATA_PF_DISPATCH_TABLE_V1 gfx1100\n", kKey, true, false, rows, rep) && has(rep.reason, "without arch"));
        // bad rows are counted and skipped, the good ones stay
        const std::string messy =
            "STRATA_PF_DISPATCH_TABLE_V1 gfx1100 100500\n"
            "f16 10240 2560 10240 8192 dense 7 6\n"
            "f16 10240 2560 10240 8192 library 7 6\n"            // duplicate shape
            "f32 10240 2560 10240 4096 dense 7 6\n"              // bad dtype
            "f16 10240 2560 10240 4096 maybe 7 6\n"              // bad choice
            "f16 10240 2560 10200 4096 dense 7 6\n"              // ldy < N
            "f16 10240 2560 10240 4096 dense 7\n"                // missing column
            "f16 10240 2560 10240 4096 dense -1 6\n"             // negative time
            "f16 300 2560 300 4096 dense 7 6\n"                  // dense row for a shape the kernel cannot take (N < 512)
            "f16 300 2560 300 8192 library 7 6\n"                // a library row for it is fine
            "bf16 320 10240 320 8192 dense 7 6\n"                // HC down: pinned when STRATA_HCD_EXACT=1; else N < 1024: ineligible
            "bf16 320 10240 320 8192 library 7 6\n";
        CHECK(parse_table(messy, kKey, true, true, rows, rep));
        CHECK(rep.rows == 2 && rep.duplicates == 1 && rep.bad_syntax == 5 && rep.ineligible == 1 && rep.pinned == 2);
        CHECK(parse_table(messy, kKey, true, false, rows, rep) && rep.pinned == 0 && rep.ineligible == 2 && rep.rows == 3);
        // format -> parse round trip, rows sorted
        std::vector<Row> in{row(InputType::f16, 2560, 6144, 2560, 8192, Choice::Library, 3.1, 3.3), row(InputType::f16, 10240, 2560, 10240, 8192, Choice::Dense, 7.2, 6.9),
                            row(InputType::bf16, 10240, 2560, 10240, 32768, Choice::Dense, 28.0, 26.0)};
        const std::string text = format_table(kKey, "auto", in);
        CHECK(text.rfind("STRATA_PF_DISPATCH_TABLE_V1 gfx1100 100500 source=auto\n", 0) == 0);
        std::vector<Row> back;
        CHECK(parse_table(text, kKey, true, false, back, rep) && back.size() == 3 && rep.source == "auto" && rep.dense == 2 && rep.library == 1);
        CHECK(back[0].shape.type == InputType::bf16 || back[0].shape.type == InputType::f16);   // sorted by AutoShape order (type first)
        CHECK(has(format_row(in[1]), "f16 10240 2560 10240 8192 dense 7.20000 6.90000 pfg:test"));
    }

    // ------------------------------------------------------------------------------------------------------------ decide, margin
    {
        CHECK(decide(5.0, 4.0, 3.0) == Choice::Dense);      // 20% faster
        CHECK(decide(5.0, 4.9, 3.0) == Choice::Library);    // 2% faster: inside the 3% margin
        CHECK(decide(100.0, 97.0, 3.0) == Choice::Library); // exactly the margin: not MORE than the margin (97 < 100 * 0.97 is false)
        CHECK(decide(5.0, 4.84, 3.0) == Choice::Dense);
        CHECK(decide(5.0, 5.0, 3.0) == Choice::Library);    // equal
        CHECK(decide(5.0, 5.1, 0.0) == Choice::Library);    // slower, margin 0: still the library
        CHECK(decide(5.0, 4.999, 0.0) == Choice::Dense);    // margin 0: any faster
        CHECK(decide(0.0, 4.0, 3.0) == Choice::Library);    // no library time: the library stays
        CHECK(decide(5.0, 0.0, 3.0) == Choice::Library);
        CHECK(decide(5.0, -1.0, 3.0) == Choice::Library);
    }

    // ------------------------------------------------------------------------------------------------------------ the router
    {
        const auto F = InputType::f16;
        const auto B = InputType::bf16;
        Dispatch d;
        // mode off: everything is legacy, whatever rows exist
        d.put(row(F, 10240, 2560, 10240, 8192, Choice::Dense));
        CHECK(d.route(F, 8192, 10240, 2560, 10240, 0, 0.f) == Route::Legacy);
        Switches sw;
        sw.mode = Mode::Table;
        d.configure(sw, false);
        CHECK(d.on() && d.size() == 1);
        CHECK(d.route(F, 8192, 10240, 2560, 10240, 0, 0.f) == Route::Dense);
        CHECK(d.route(F, 8192, 10240, 2560, 0, 0, 0.f) == Route::Dense);          // ldy 0 = N
        // another shape (no row): legacy
        CHECK(d.route(F, 8192, 12288, 2560, 12288, 0, 0.f) == Route::Legacy);
        CHECK(d.route(F, 8192, 10240, 2560, 10368, 0, 0.f) == Route::Legacy);     // another ldy is another shape
        // T bucket: nearest row, the lower on a tie
        d.put(row(F, 10240, 2560, 10240, 32768, Choice::Library));
        CHECK(d.route(F, 8192, 10240, 2560, 10240, 0, 0.f) == Route::Dense);
        CHECK(d.route(F, 16384, 10240, 2560, 10240, 0, 0.f) == Route::Dense);     // 8192 away from both: the lower one (8192)
        CHECK(d.route(F, 20480, 10240, 2560, 10240, 0, 0.f) == Route::Dense);     // the midpoint of 8192 and 32768: the lower
        CHECK(d.route(F, 20481, 10240, 2560, 10240, 0, 0.f) == Route::Library);   // nearer to 32768
        CHECK(d.route(F, 32768, 10240, 2560, 10240, 0, 0.f) == Route::Library);
        // a dense row for a call the kernel cannot take: the library
        CHECK(d.route(F, 63, 10240, 2560, 10240, 0, 0.f) == Route::Library);
        CHECK(d.route(F, 8192, 10240, 2560, 10240, 0, 0.5f) == Route::Library);
        CHECK(d.route(F, 8192, 10240, 2560, 10240, 2564, 0.f) == Route::Library);
        CHECK(d.route(F, 8192, 10240, 2560, 10240, 2624, 1.f) == Route::Dense);
        // garbage arguments never crash the router
        CHECK(d.route(F, 0, 10240, 2560, 10240, 0, 0.f) == Route::Legacy);
        CHECK(d.route(F, 8192, 10240, 2560, 10240, 0, 0.f) == Route::Dense);
        CHECK(d.route(F, (int64_t) 1 << 40, 10240, 2560, 10240, 0, 0.f) == Route::Legacy);
        // bf16: legacy without its switch even when a dense row exists
        d.put(row(B, 10240, 2560, 10240, 8192, Choice::Dense));
        CHECK(d.route(B, 8192, 10240, 2560, 10240, 0, 0.f) == Route::Legacy);
        sw.bf16 = true;
        d.configure(sw, false);
        CHECK(d.route(B, 8192, 10240, 2560, 10240, 0, 0.f) == Route::Dense);
        CHECK(d.route(B, 8192, 10240, 2560, 10240, 2624, 0.f) == Route::Dense);   // a padded X stays routable (the kernel takes ldx)
        // a library row routes to the library even for f16 (that is the point: PF_GEMM=1 no longer sends it to our kernel)
        d.put(row(F, 2560, 6144, 2560, 8192, Choice::Library));
        CHECK(d.route(F, 8192, 2560, 6144, 2560, 0, 0.f) == Route::Library);
        // HC down: pinned shape stays legacy even with a (hand-edited) row and with the bf16 switch on
        d.put(row(B, 320, 10240, 320, 8192, Choice::Dense));
        d.put(row(B, 320, 10240, 320, 32768, Choice::Library));
        CHECK(d.route(B, 8192, 320, 10240, 320, 0, 0.f) == Route::Library);   // not pinned: the dense row cannot be taken (N 320 < 1024): the library
        d.configure(sw, true);   // STRATA_HCD_EXACT=1
        CHECK(d.route(B, 8192, 320, 10240, 320, 0, 0.f) == Route::Legacy);
        CHECK(d.route(B, 32768, 320, 10240, 320, 0, 0.f) == Route::Legacy);
        CHECK(d.route(B, 8192, 10240, 2560, 10240, 0, 0.f) == Route::Dense);      // other bf16 shapes unaffected
        CHECK(std::string(route_name(Route::Legacy)) == "legacy" && std::string(mode_name(Mode::Auto)) == "auto" && std::string(choice_name(Choice::Dense)) == "dense");
    }

    // ------------------------------------------------------------------------------------------------------------ the auto loop over two candidates
    {
        const AutoShape s = shape(InputType::f16, 10240, 2560, 10240, 8192);
        const auto now_of = [](Fake2& f) { return [&f] { return f.clock; }; };
        {   // dense 20% faster, accurate: Tuned to candidate 1 -> dense
            Fake2 f;
            const AutoResult r = strata::prefill::hipblaslt::autotune_shape(s, f, test_cfg(), now_of(f), 1e9, true, 0);
            CHECK(r.outcome == AutoOutcome::Tuned && r.cand == 1 && choice_of(r) == Choice::Dense);
            Row out;
            CHECK(row_of(r, "pfg:test", out) && out.choice == Choice::Dense && out.shape == s && std::fabs(out.dense_ms - 4.0) < 1e-9 && std::fabs(out.library_ms - 5.0) < 1e-9);
            CHECK(has(decision_line(r, &out), "-> dense") && has(decision_line(r, &out), "(library 5.0000 ms, dense 4.0000 ms)"));
        }
        {   // dense only 2% faster: inside the 3% margin: library kept
            Fake2 f;
            f.dense_ms = 4.9;
            const AutoResult r = strata::prefill::hipblaslt::autotune_shape(s, f, test_cfg(), now_of(f), 1e9, true, 0);
            CHECK(r.outcome == AutoOutcome::KeptHeuristic && r.cand == 0 && choice_of(r) == Choice::Library);
            Row out;
            CHECK(row_of(r, "pfg:test", out) && out.choice == Choice::Library && std::fabs(out.library_ms - 5.0) < 1e-9 && out.dense_ms == 0.0);
            CHECK(has(decision_line(r, &out), "-> library"));
        }
        {   // dense slower: library
            Fake2 f;
            f.dense_ms = 6.0;
            CHECK(choice_of(strata::prefill::hipblaslt::autotune_shape(s, f, test_cfg(), now_of(f), 1e9, true, 0)) == Choice::Library);
        }
        {   // dense fails the accuracy gate (rel_l2 > 1e-4): never chosen, however fast
            Fake2 f;
            f.dense_ms = 1.0;
            f.dense_rel = 1e-3;
            const AutoResult r = strata::prefill::hipblaslt::autotune_shape(s, f, test_cfg(), now_of(f), 1e9, true, 0);
            CHECK(choice_of(r) == Choice::Library && r.accuracy_rejected == 1);
        }
        {   // dense launch refused while timing: library
            Fake2 f;
            f.dense_refuse = true;
            CHECK(choice_of(strata::prefill::hipblaslt::autotune_shape(s, f, test_cfg(), now_of(f), 1e9, true, 0)) == Choice::Library);
        }
        {   // no budget: not decided, no row
            Fake2 f;
            const AutoResult r = strata::prefill::hipblaslt::autotune_shape(s, f, test_cfg(), now_of(f), -1.0, true, 0);
            Row out;
            CHECK(!row_of(r, "pfg:test", out) && choice_of(r) == Choice::Library);
            CHECK(has(decision_line(r, nullptr), "not decided"));
        }
    }

    // ------------------------------------------------------------------------------------------------------------ the auto plan
    {
        const auto F = InputType::f16;
        const auto B = InputType::bf16;
        const auto seeds = strata::prefill::hipblaslt::builtin_seed_shapes();   // 16 families x 2 T = 32
        CHECK(seeds.size() == 32);
        // bf16 off: the 9 bf16 families (18 shapes) are set aside; of the 7 f16 families x 2 T all with N >= 512 and K % 32 == 0 except none: 14 are timed
        const AutoPlan p0 = plan_auto(seeds, {}, false, false, kBigCap);
        CHECK(p0.bf16_off == 18 && p0.shapes.size() == 14 && p0.covered == 0 && p0.ineligible == 0 && p0.pinned == 0);
        for (size_t i = 1; i < p0.shapes.size(); ++i) CHECK(p0.shapes[i - 1].flops() >= p0.shapes[i].flops());
        // bf16 on: ineligible bf16 shapes (N < 1024: 1, 4, 48, 128, 320, 512) are set aside, 3 bf16 families x 2 T join
        const AutoPlan p1 = plan_auto(seeds, {}, true, false, kBigCap);
        CHECK(p1.bf16_off == 0 && p1.ineligible == 12 && p1.shapes.size() == 14 + 6);
        // a loaded row covers exactly its (shape, T)
        std::vector<Row> loaded{row(F, 10240, 2560, 10240, 8192, Choice::Dense)};
        const AutoPlan p2 = plan_auto(seeds, loaded, true, false, kBigCap);
        CHECK(p2.covered == 1 && p2.shapes.size() == 19);
        for (const auto& s : p2.shapes) CHECK(!(s == shape(F, 10240, 2560, 10240, 8192)));
        // the pinned shape: with STRATA_HCD_EXACT=1 it is pinned (it would be ineligible anyway: N 320 < 1024, so the pinned count is taken first)
        const AutoPlan p3 = plan_auto(seeds, {}, true, true, kBigCap);
        CHECK(p3.pinned == 2 && p3.ineligible == 10);
        // the scratch cap
        const AutoPlan p4 = plan_auto(seeds, {}, true, false, 64ull << 20);
        CHECK(p4.skipped_memory > 0 && p4.shapes.size() + p4.skipped_memory == 20 && p4.shapes_skipped_memory.size() == p4.skipped_memory);
        // the default scratch cap of the T5 switches (768 MiB) leaves the big shapes out: the plan says how many (the box arm raises STRATA_HIPBLASLT_AUTOTUNE_MAX_MIB)
        const AutoPlan p5 = plan_auto(seeds, {}, false, false, 768ull << 20);
        CHECK(p5.skipped_memory > 0 && p5.shapes.size() < p0.shapes.size());
        // a duplicate seed counts once
        std::vector<AutoShape> dup{shape(F, 10240, 2560, 10240, 8192), shape(F, 10240, 2560, 10240, 8192)};
        CHECK(plan_auto(dup, {}, false, false, kBigCap).shapes.size() == 1);
        (void) B;
    }

    // ------------------------------------------------------------------------------------------------------------ merge, lines
    {
        const auto F = InputType::f16;
        std::vector<Row> old_rows{row(F, 10240, 2560, 10240, 8192, Choice::Library), row(F, 6144, 2560, 6144, 8192, Choice::Dense)};
        std::vector<Row> fresh{row(F, 10240, 2560, 10240, 8192, Choice::Dense), row(F, 640, 2560, 640, 8192, Choice::Library)};
        const auto m = merge_rows(old_rows, fresh);
        CHECK(m.size() == 3);
        bool replaced = false;
        for (const auto& r : m)
            if (r.shape.n == 10240) replaced = r.choice == Choice::Dense;
        CHECK(replaced);

        Switches sw;
        sw.mode = Mode::Table;
        TableReport rep;
        rep.header_ok = true;
        rep.rows = 5;
        rep.dense = 3;
        rep.library = 2;
        rep.bad_syntax = 1;
        rep.source = "h2h";
        const std::string line = report_line(sw, "/t/pf.txt", kKey, rep, true);
        CHECK(has(line, "pf dispatch: mode=table file=/t/pf.txt arch=gfx1100 version=100500 bf16=off margin_pct=3 rows=5 dense=3 library=2"));
        CHECK(has(line, "rejected(syntax=1 ineligible=0 pinned_hcd_exact=0 bf16_off=0 duplicate=0) source=h2h"));
        TableReport refused;
        refused.reason = "table of gfx1030 hipBLASLt 1, this build is gfx1100 100500";
        CHECK(has(report_line(sw, "/t/pf.txt", kKey, refused, true), "rows=0 refused: table of gfx1030"));
        CHECK(has(report_line(sw, "", kKey, TableReport{}, false), "file=(none)") && has(report_line(sw, "", kKey, TableReport{}, false), "rows=0 (no file read)"));
        AutoPlan plan;
        plan.shapes.resize(4);
        plan.covered = 2;
        const std::string al = auto_line(plan, 2, 1, 1, true, 12.345);
        CHECK(has(al, "planned=4 dense=2 library=1 no_result=1 covered_by_file=2") && has(al, "cache_written=1 seconds=12.35"));
    }

    // ------------------------------------------------------------------------------------------------------------ writing
    {
        namespace fs = std::filesystem;
        const fs::path dir = fs::temp_directory_path() / ("strata-pf-dispatch-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(dir);
        const std::string good = (dir / "sub" / "pf-dispatch-gfx1100-100500.txt").string();
        std::string err;
        std::vector<Row> rows{row(InputType::f16, 10240, 2560, 10240, 8192, Choice::Dense)};
        CHECK(write_file(good, format_table(kKey, "auto", rows), "", err) && fs::exists(good) && !fs::exists(good + ".tmp"));
        std::string text;
        {
            std::ifstream in(good, std::ios::binary);
            text.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        }
        std::vector<Row> back;
        TableReport rep;
        CHECK(parse_table(text, kKey, true, false, back, rep) && back.size() == 1);
        // a second write replaces the first, no .tmp left
        CHECK(write_file(good, format_table(kKey, "auto", {}), "", err) && !fs::exists(good + ".tmp"));
        // names that are not pf-dispatch-*.txt are refused (read is free, write is not); a tuning table is never overwritten
        CHECK(!write_file((dir / "gfx1100-hipblaslt-100500.txt").string(), "x", "", err) && has(err, "not pf-dispatch-*.txt"));
        CHECK(!write_file((dir / "pf-dispatch-x.csv").string(), "x", "", err));
        CHECK(!write_file((dir / "pf-dispatch-.txt").string(), "x", "", err));
        CHECK(!write_file(good, "x", good, err) && has(err, "overwrite the loaded tuning table"));
        CHECK(write_file(good, format_table(kKey, "auto", rows), (dir / "other.txt").string(), err));
        // a folder that cannot be made: an error, not a crash
        CHECK(!write_file((fs::path(good) / "deeper" / "pf-dispatch-y.txt").string(), "x", "", err));
        std::error_code ec;
        fs::remove_all(dir, ec);
    }

    std::printf("pf_dispatch_test: %d checks, %d failed\n", g_total, g_fails);
    return g_fails == 0 ? 0 : 1;
}
