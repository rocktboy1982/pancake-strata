// env_dump_test.cpp - host test of include/strata/core/env_dump.hpp (STRATA_ENV_DUMP, default off).
#include "strata/core/env_dump.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
    // the entries of a given block: only STRATA_*, sorted by name
    char a[] = "STRATA_B=2", b[] = "PATH=/x", c[] = "STRATA_A=1", d[] = "STRATAX=3";
    char* env[] = {a, b, c, d, nullptr};
    const auto e = strata::core::strata_env_entries(env);
    CHECK(e.size() == 2);
    CHECK(e.size() == 2 && e[0] == "STRATA_A=1" && e[1] == "STRATA_B=2");
    CHECK(strata::core::strata_env_entries(nullptr).empty());

    // off by default: nothing is printed unless STRATA_ENV_DUMP=1
    std::FILE* f = std::tmpfile();
    CHECK(f != nullptr);
#if defined(_WIN32)
    _putenv_s("STRATA_ENV_DUMP", "");
#else
    unsetenv("STRATA_ENV_DUMP");
#endif
    CHECK(strata::core::dump_strata_env(f) == 0);
    CHECK(std::ftell(f) == 0);
#if defined(_WIN32)
    _putenv_s("STRATA_ENV_DUMP", "1");
#else
    setenv("STRATA_ENV_DUMP", "1", 1);
#endif
    CHECK(strata::core::dump_strata_env(f) >= 1);   // at least STRATA_ENV_DUMP itself
    CHECK(std::ftell(f) > 0);
    CHECK(strata::core::dump_strata_env(nullptr) == 0);
    std::fclose(f);
    if (fails == 0) std::printf("env_dump_test: ok\n");
    return fails == 0 ? 0 : 1;
}
