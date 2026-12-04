// src/core/window_split_test.cpp - CPU unit tests for STRATA_WINDOW_SPLIT's record, cap parse and line format (strata/core/window_split.hpp).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#include "strata/core/window_split.hpp"

#include <cmath>
#include <cstdio>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
    using namespace strata::core;

    // env parse: unset / empty / 0 / junk = off, 1 = default cap, N > 1 = N
    CHECK(window_split_cap(nullptr) == 0);
    CHECK(window_split_cap("") == 0);
    CHECK(window_split_cap("0") == 0);
    CHECK(window_split_cap("-3") == 0);
    CHECK(window_split_cap("abc") == 0);
    CHECK(window_split_cap("1") == 8192);
    CHECK(window_split_cap("50") == 50);
    CHECK(window_split_cap("99999999") == 1000000);

    // off: nothing is stored
    WindowSplitLog off(window_split_cap(nullptr));
    CHECK(!off.on());
    WindowSplitRec r;
    r.T = 5; r.tokens = 3;
    off.add(r);
    CHECK(off.size() == 0 && off.dropped() == 0);

    // the parts sum to the period; rest() is run minus its named parts
    r.head = 0.1; r.presync = 0.2; r.adapt = 0.3; r.pre = 0.4;
    r.run = 18.0; r.wait = 9.0; r.pool = 6.0; r.stage = 0.5;
    r.plan = 0.2; r.actq = 0.1; r.jobs = 0.3; r.cpu = 5.4;
    r.commit = 0.6; r.draft = 2.5; r.join = 0.7; r.tail = 0.05;
    CHECK(std::fabs(r.period() - (0.1 + 0.2 + 0.3 + 0.4 + 18.0 + 0.6 + 2.5 + 0.7 + 0.05)) < 1e-12);
    CHECK(std::fabs(r.rest() - 2.5) < 1e-12);

    // cap: records past it are counted, not kept
    WindowSplitLog on(2);
    CHECK(on.on());
    on.add(r); on.add(r); on.add(r);
    CHECK(on.size() == 2 && on.dropped() == 1);
    CHECK(on.header().find("2 windows kept (1 dropped past the cap of 2)") != std::string::npos);
    on.reset();
    CHECK(on.size() == 0 && on.dropped() == 0);

    // the line: stable key=value fields the analysis script reads
    const std::string line = WindowSplitLog::format(7, r);
    CHECK(line.rfind("strata window split: w=7 T=5 tok=3 pw=0 period=", 0) == 0);
    CHECK(line.find(" run=18.000 wait=9.000 pool=6.000 stage=0.500 rest=2.500 ") != std::string::npos);
    CHECK(line.find(" plan=0.200 actq=0.100 jobs=0.300 cpu=5.400 ") != std::string::npos);
    CHECK(line.find(" join=0.700 tail=0.050") != std::string::npos);

    if (fails == 0) std::printf("window_split_test: all checks passed\n");
    return fails == 0 ? 0 : 1;
}
