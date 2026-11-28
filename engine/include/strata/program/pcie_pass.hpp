// STRATA_NO_PCIE_PASS=1 (LEADS.md Part X X5, tka3220 5fe026bf88, MIT; opt-in, lossy-small): the PCIe share is 0 and the verify windows leave
// the PCIe pass out.  v0.2.23 already does that with an explicit --pcie-frac 0 plus STRATA_PCIE_OFF=1; this switch is those two together, so
// a preset that gives no --pcie-frac gets them too.  Header-only so a CPU test can run it (tests/program/pcie_pass_test.cpp); the
// refusals (layer split, helper GPUs, --batch, PcieAuto ...) stay in generate.cpp, where STRATA_PCIE_OFF's own are.
#pragma once

#include <cstdlib>

namespace strata::program {

struct PciePassRequest {
    double pcie_frac = -1.0;   ///< the share to run with (negative: not given, the engine decides as before)
    bool pcie_off = false;     ///< ask for set_pcie_off (STRATA_PCIE_OFF's path)
};

/// `no_pass`: STRATA_NO_PCIE_PASS is 1.  `pcie_off_env`: STRATA_PCIE_OFF (nullptr = unset; any non-zero number asks).  `pcie_frac`: --pcie-frac
/// (negative = not given).  An explicit share is never changed: STRATA_NO_PCIE_PASS with --pcie-frac 0.25 keeps 0.25 and STRATA_PCIE_OFF then
/// refuses ("it needs an explicit --pcie-frac 0"), as it always did.
inline PciePassRequest pcie_pass_request(bool no_pass, const char* pcie_off_env, double pcie_frac) {
    PciePassRequest r;
    r.pcie_frac = (no_pass && pcie_frac < 0.0) ? 0.0 : pcie_frac;
    r.pcie_off = no_pass || (pcie_off_env != nullptr && std::atoi(pcie_off_env) != 0);
    return r;
}

}  // namespace strata::program
