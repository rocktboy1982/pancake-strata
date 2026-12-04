// spec_adapt_replay - the offline replay of STRATA_SPEC_ADAPT (include/strata/spec/accept_ctl.hpp): how fast the controller finds the best draft cutoff of a workload and what it
// costs on the way, from a table of MEASURED fixed-cutoff runs.
//
//   spec_adapt_replay TABLE.tsv [--windows 4000] [--noise 0.15] [--start 0.5] [--period 16] [--seed 1]
//   spec_adapt_replay --selftest
//
// TABLE.tsv: one row per (case, cutoff), tab separated: `case  cutoff  tokens_per_window  ms_per_window`, '#' lines are comments.  The numbers come from the fixed-cutoff arms of spec 520
// (`--spec-min-p` 0.35 / 0.5 / 0.65 / 0.8): the `strata decode timing:` line of each request gives `y tokens/window` and `z ms/window`.  A cutoff between two rows takes the nearest row.
// For every case the tool prints the best fixed cutoff, the controller's mean rate (all tokens over all milliseconds of a simulated run of --windows windows with relative noise --noise
// on both numbers of every window, the controller starting at --start), the rate of the starting cutoff, and the share of windows spent at each cutoff.  `--selftest` replays synthetic
// tables and checks the controller ends within 3 percent of the best fixed rate on a clear peak and loses under 3 percent on a plateau.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "strata/spec/accept_ctl.hpp"

namespace {

struct Row { double cutoff, tpw, mspw; };
using Table = std::map<std::string, std::vector<Row>>;

const Row& nearest(const std::vector<Row>& rows, double c) {
    const Row* best = &rows[0];
    for (const Row& r : rows)
        if (std::fabs(r.cutoff - c) < std::fabs(best->cutoff - c)) best = &r;
    return *best;
}

struct Result { double best_cutoff, best_rate, start_rate, ctl_rate; std::vector<std::pair<double, int>> share; };

Result replay(const std::vector<Row>& rows, int windows, double noise, double start, int period, unsigned seed) {
    strata::spec::AcceptCtl::Config cfg;
    cfg.on = true;
    cfg.period = period;
    strata::spec::AcceptCtl ctl(cfg, start);
    std::mt19937 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    Result r{};
    r.best_rate = -1;
    for (const Row& row : rows)
        if (row.tpw / row.mspw > r.best_rate) { r.best_rate = row.tpw / row.mspw; r.best_cutoff = row.cutoff; }
    const Row& s = nearest(rows, start);
    r.start_rate = s.tpw / s.mspw;
    double tok = 0, ms = 0;
    std::map<int, int> share;
    for (int w = 0; w < windows; ++w) {
        const Row& row = nearest(rows, ctl.cutoff());
        const double t = std::max(1.0, row.tpw * (1.0 + noise * nd(rng)));
        const double m = std::max(0.1 * row.mspw, row.mspw * (1.0 + noise * nd(rng)));
        tok += t; ms += m;
        ++share[(int) std::lround(ctl.cutoff() * 100)];
        ctl.window((int) std::lround(t), m);
    }
    r.ctl_rate = tok / ms;
    for (auto& kv : share) r.share.emplace_back(kv.first / 100.0, kv.second);
    return r;
}

Table read_table(const std::string& path) {
    Table t;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        std::string c;
        Row r{};
        if (std::getline(ss, c, '\t') && (ss >> r.cutoff >> r.tpw >> r.mspw) && r.mspw > 0 && r.tpw > 0) t[c].push_back(r);
    }
    return t;
}

int selftest() {
    int bad = 0;
    auto check = [&](bool ok, const char* what) { if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++bad; } };
    // a clear peak at 0.65: tokens per window and ms per window both move with the cutoff
    std::vector<Row> peak, flat;
    for (double c = 0.2; c <= 0.801; c += 0.1) {
        const double rate = 0.45 - 0.9 * (c - 0.65) * (c - 0.65);          // tokens per ms
        peak.push_back({c, 3.0, 3.0 / rate});
        flat.push_back({c, 3.0, 3.0 / 0.30});
    }
    const Result a = replay(peak, 6000, 0.10, 0.5, 16, 7);
    std::printf("peak: best fixed %.2f at %.4f tok/ms, start %.4f, controller %.4f (%.1f%% of best)\n", a.best_cutoff, a.best_rate, a.start_rate, a.ctl_rate, 100.0 * a.ctl_rate / a.best_rate);
    check(a.ctl_rate >= 0.97 * a.best_rate, "the controller reaches 97% of the best fixed rate on a clear peak");
    check(a.ctl_rate >= a.start_rate, "and is not worse than its starting cutoff");
    const Result b = replay(flat, 6000, 0.10, 0.5, 16, 8);
    std::printf("flat: best fixed %.2f at %.4f tok/ms, controller %.4f (%.1f%% of best)\n", b.best_cutoff, b.best_rate, b.ctl_rate, 100.0 * b.ctl_rate / b.best_rate);
    check(b.ctl_rate >= 0.97 * b.best_rate, "a plateau costs under 3%");
    // a table read back
    std::vector<Row> one{{0.5, 3.0, 10.0}};
    const Result c = replay(one, 500, 0.0, 0.5, 16, 1);
    check(std::fabs(c.ctl_rate - 0.3) < 0.01, "a one-row table is replayed as that row");
    std::printf(bad ? "spec_adapt_replay selftest: %d FAILED\n" : "spec_adapt_replay selftest: ok\n", bad);
    return bad ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--selftest") == 0) return selftest();
    if (argc < 2) { std::fprintf(stderr, "usage: spec_adapt_replay TABLE.tsv [--windows N] [--noise X] [--start C] [--period P] [--seed S] | --selftest\n"); return 2; }
    int windows = 4000, period = 16;
    double noise = 0.15, start = 0.5;
    unsigned seed = 1;
    for (int i = 2; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--windows")) windows = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--noise")) noise = std::atof(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--start")) start = std::atof(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--period")) period = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--seed")) seed = (unsigned) std::atoi(argv[i + 1]);
    }
    const Table t = read_table(argv[1]);
    if (t.empty()) { std::fprintf(stderr, "spec_adapt_replay: no rows in %s\n", argv[1]); return 2; }
    for (const auto& kv : t) {
        const Result r = replay(kv.second, windows, noise, start, period, seed);
        std::printf("%-14s best fixed %.2f (%.4f tok/ms)  start %.2f (%.4f)  controller %.4f = %+.1f%% against start, %.1f%% of best;  time at cutoff:", kv.first.c_str(), r.best_cutoff,
                    r.best_rate, start, r.start_rate, r.ctl_rate, 100.0 * (r.ctl_rate / r.start_rate - 1.0), 100.0 * r.ctl_rate / r.best_rate);
        for (const auto& s : r.share) std::printf(" %.2f:%d%%", s.first, 100 * s.second / windows);
        std::printf("\n");
    }
    return 0;
}
