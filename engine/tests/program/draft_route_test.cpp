// draft_route (include/strata/program/draft_route.hpp, --draft-rule route): the size classes, the prior, the learning and the exploring.  No GPU.
#include <cstdio>
#include <string>

#include "strata/program/draft_route.hpp"

using namespace strata::program::draft_route;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    CHECK(size_bucket(0) == 0 && size_bucket(4095) == 0 && size_bucket(4096) == 1 && size_bucket(16383) == 1 && size_bucket(16384) == 2);
    CHECK(size_bucket(49151) == 2 && size_bucket(49152) == 3 && size_bucket(200000) == 3);
    CHECK(prior_df2(0) && prior_df2(1) && !prior_df2(2) && !prior_df2(3));

    Stats s;                                               // a short-prompt class: DFlash2 first, then the MTP is tried twice, then the faster
    CHECK(choose(s, 0, 0).df2);
    record(s, true, 100.0);
    CHECK(choose(s, 0, 1).df2);                            // one DFlash2 sample is not enough
    record(s, true, 100.0);
    Decision d = choose(s, 0, 2);
    CHECK(!d.df2 && d.reason.find("other drafter") != std::string::npos);
    record(s, false, 90.0);
    CHECK(!choose(s, 0, 3).df2);                           // the MTP still has one sample
    record(s, false, 90.0);
    d = choose(s, 0, 4);
    CHECK(d.df2 && d.reason.find("learned") != std::string::npos);   // DFlash2 100 against MTP 90: DFlash2, not an exploring turn
    CHECK(choose(s, 0, 11).df2 == false);                  // 100 against 90 is not close: every 12th (r % 12 == 11) tries the MTP
    CHECK(choose(s, 0, 11).reason.find("exploring") != std::string::npos);

    Stats l;                                               // a long-prompt class starts on the MTP and keeps it while it is not behind
    CHECK(!choose(l, 2, 0).df2 && !choose(l, 3, 0).df2);
    record(l, false, 50.0);
    record(l, false, 50.0);
    CHECK(choose(l, 2, 2).df2);                            // then DFlash2 is tried
    record(l, true, 46.0);
    record(l, true, 46.0);
    CHECK(!choose(l, 2, 4).df2);                           // MTP 50 against DFlash2 46: the prior's drafter stays
    for (int i = 0; i < 12; ++i) record(l, true, 80.0);    // DFlash2 turns out clearly faster for this class: it takes over
    CHECK(choose(l, 2, 5).df2);

    Stats c;                                               // equal speeds: the prior's drafter, the other every 6th request
    record(c, true, 100.0); record(c, true, 100.0); record(c, false, 99.0); record(c, false, 99.0);
    CHECK(choose(c, 1, 0).df2 && !choose(c, 1, 5).df2 && choose(c, 1, 6).df2);

    Stats m;                                               // the smoothing: the first sample as it is, then 0.65 / 0.35
    record(m, true, 100.0);
    CHECK(m.tps[1] == 100.0 && m.n[1] == 1);
    record(m, true, 200.0);
    CHECK(m.tps[1] > 134.9 && m.tps[1] < 135.1 && m.n[1] == 2);

    // the threshold of the prior (STRATA_DRAFT_ROUTE_MTP_MIN): the default is the size classes' prior, a caller's threshold moves it
    for (int64_t n : {0, 4095, 16383, 16384, 49152, 200000})
        CHECK(prior_df2_by_size(n, kMtpMinDefault) == prior_df2(size_bucket(n)));
    CHECK(prior_df2_by_size(24575, 24576) && !prior_df2_by_size(24576, 24576) && prior_df2_by_size(20000, 32768) && !prior_df2_by_size(40000, 12288));
    Stats o;                                               // override 1 / 0 decide the first request and the tie-break; -1 keeps the class's prior
    CHECK(choose(o, 2, 0).df2 == false && choose(o, 2, 0, 1).df2 && !choose(o, 2, 0, 0).df2);   // a 16K..48K prompt below a 24K threshold starts on DFlash2
    CHECK(choose(o, 1, 0).df2 && !choose(o, 1, 0, 0).df2 && choose(o, 1, 0, -1).df2);          // a 12K prompt above a 12K threshold starts on the MTP
    CHECK(choose(o, 2, 0, -1).df2 == choose(o, 2, 0).df2);

    if (failed) { std::fprintf(stderr, "draft_route_test: %d failure(s)\n", failed); return 1; }
    std::printf("draft_route_test: ok\n");
    return 0;
}
