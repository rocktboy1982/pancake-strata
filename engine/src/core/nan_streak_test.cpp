// nan_streak_test.cpp - host test of include/strata/core/nan_streak.hpp (STRATA_NAN_RESTART).  No GPU.
#include "strata/core/nan_streak.hpp"

#include <cstdio>

using strata::core::NanStreak;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)

int main() {
    // parse: only a positive integer up to 1000 turns it on
    CHECK(NanStreak::limit_from_text(nullptr) == 0);
    CHECK(NanStreak::limit_from_text("") == 0);
    CHECK(NanStreak::limit_from_text("0") == 0);
    CHECK(NanStreak::limit_from_text("-3") == 0);
    CHECK(NanStreak::limit_from_text("abc") == 0);
    CHECK(NanStreak::limit_from_text("2x") == 0);
    CHECK(NanStreak::limit_from_text("1") == 1);
    CHECK(NanStreak::limit_from_text("2") == 2);
    CHECK(NanStreak::limit_from_text("1000") == 1000);
    CHECK(NanStreak::limit_from_text("1001") == 0);

    // off: nothing ever escalates and nothing is counted
    {
        NanStreak s(0);
        CHECK(!s.on());
        for (int i = 0; i < 50; ++i) s.hit();
        CHECK(!s.escalate() && s.streak() == 0 && s.total() == 0);
        NanStreak neg(-4);
        neg.hit();
        CHECK(!neg.on() && !neg.escalate());
    }
    // n = 2: two failed requests in a row escalate, a clean request in between resets
    {
        NanStreak s(2);
        CHECK(s.on() && s.limit() == 2 && !s.escalate());
        s.hit();
        CHECK(s.streak() == 1 && !s.escalate());
        s.clean();
        CHECK(s.streak() == 0 && s.total() == 1);
        s.hit();
        CHECK(!s.escalate());
        s.hit();
        CHECK(s.escalate() && s.streak() == 2 && s.total() == 3);
    }
    // n = 1: the first event escalates
    {
        NanStreak s(1);
        CHECK(!s.escalate());
        s.hit();
        CHECK(s.escalate());
    }
    // the q4base pattern of start 9 (74 of 79 requests): with n = 2 the process would have ended at the second failed request
    {
        NanStreak s(2);
        int ended_at = -1;
        for (int req = 1; req <= 79 && ended_at < 0; ++req) {
            const bool nf = req >= 3;   // clean, clean, then failing
            if (nf) s.hit(); else s.clean();
            if (s.escalate()) ended_at = req;
        }
        CHECK(ended_at == 4);
    }
    if (g_fail == 0) std::printf("nan_streak_test: all checks passed\n");
    return g_fail == 0 ? 0 : 1;
}
