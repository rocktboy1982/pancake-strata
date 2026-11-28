// Row counts of the --batch-mtp windows when --spec reaches past the narrow window (--lookup-max-t above 8).
// Header-only so a CPU test can run it (engine/tests/program/batch_window_rows_test.cpp).
// LEADS.md Part X, ElXreno 88cfc12d67 (MIT): the verifier was sized for kVerifyNarrowT rows only and the drafter for --spec rows.
#pragma once

#include <algorithm>

namespace strata::program {

/// The verifier's window for --batch-mtp without STRATA_PIPED_MTP: the narrow window, or --spec rows when that is more.
inline int batch_mtp_verify_rows(int spec, int narrow_t) { return std::max(narrow_t, spec); }

/// The rows a slot's MTP drafter is loaded for: `piped_rows` with STRATA_PIPED_MTP, else --spec capped at the narrow window (the
/// draft layer's kernels are built for it).
inline int batch_mtp_drafter_rows(bool piped, int piped_rows, int spec, int narrow_t) {
    return piped ? piped_rows : std::min(spec, narrow_t);
}

}  // namespace strata::program
