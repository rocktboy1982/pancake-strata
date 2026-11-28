// pcie_pass.hpp (STRATA_NO_PCIE_PASS, LEADS.md Part X X5): the request rule. CPU only.
#include "strata/program/pcie_pass.hpp"

#include <cstdio>
#include <cstdlib>

using strata::program::pcie_pass_request;

static int checks = 0;
static void check(bool ok, const char* what) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

int main() {
    // off (the default): v0.2.23 as it was
    auto a = pcie_pass_request(false, nullptr, -1.0);
    check(a.pcie_frac < 0.0 && !a.pcie_off, "unset: nothing changes");
    a = pcie_pass_request(false, nullptr, 0.0);
    check(a.pcie_frac == 0.0 && !a.pcie_off, "an explicit --pcie-frac 0 alone: no pcie_off");
    a = pcie_pass_request(false, "0", 0.0);
    check(!a.pcie_off, "STRATA_PCIE_OFF=0: no");
    a = pcie_pass_request(false, "1", 0.0);
    check(a.pcie_off && a.pcie_frac == 0.0, "STRATA_PCIE_OFF=1 as before");
    a = pcie_pass_request(false, "1", -1.0);
    check(a.pcie_off && a.pcie_frac < 0.0, "STRATA_PCIE_OFF=1 without a share: asks, generate.cpp refuses it");
    // on: --pcie-frac 0 and STRATA_PCIE_OFF=1 together
    a = pcie_pass_request(true, nullptr, -1.0);
    check(a.pcie_frac == 0.0 && a.pcie_off, "NO_PCIE_PASS without a share: share 0, pcie_off");
    a = pcie_pass_request(true, "0", -1.0);
    check(a.pcie_frac == 0.0 && a.pcie_off, "NO_PCIE_PASS wins over STRATA_PCIE_OFF=0");
    a = pcie_pass_request(true, nullptr, 0.25);
    check(a.pcie_frac == 0.25 && a.pcie_off, "an explicit share is kept (pcie_off then refuses in generate.cpp)");
    a = pcie_pass_request(true, nullptr, 0.0);
    check(a.pcie_frac == 0.0 && a.pcie_off, "NO_PCIE_PASS with --pcie-frac 0");
    std::printf("pcie_pass_test: %d checks passed\n", checks);
    return 0;
}
