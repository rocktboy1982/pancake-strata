// batch_window_rows.hpp (LEADS.md Part X, ElXreno 88cfc12d67): --batch-mtp windows when --spec passes the narrow window. CPU only.
#include "strata/program/batch_window_rows.hpp"

#include <cstdio>
#include <cstdlib>

using namespace strata::program;

static int checks = 0;
static void check(bool ok, const char* what) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

int main() {
    check(batch_mtp_verify_rows(4, 8) == 8, "a short --spec keeps the narrow window");
    check(batch_mtp_verify_rows(8, 8) == 8, "--spec 8");
    check(batch_mtp_verify_rows(12, 8) == 12, "--spec 12 (--lookup-max-t above 8) sizes the verifier for 12");
    check(batch_mtp_verify_rows(16, 8) == 16, "--spec 16");
    check(batch_mtp_drafter_rows(false, 0, 12, 8) == 8, "the drafter never passes the narrow window");
    check(batch_mtp_drafter_rows(false, 0, 3, 8) == 3, "a short --spec is the drafter's rows");
    check(batch_mtp_drafter_rows(true, 5, 12, 8) == 5, "STRATA_PIPED_MTP keeps its own row count");
    std::printf("batch_window_rows_test: %d checks passed\n", checks);
    return 0;
}
