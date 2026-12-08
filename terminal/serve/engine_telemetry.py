"""The engine's per-request telemetry as the server shows it (MOD_PLAN B4, STRATA_TELEMETRY=1; engine/include/strata/core/telemetry.hpp).

The engine appends two key=value fields to a request's DONE line when the switch is on (union_mean: distinct experts one layer reads per verify
window, mean over the request; cpu_critical_pct: the share of the request's windows in which the CPU pool finished after the GPU).  The server
keeps them in the history row beside hit_rate / pcie_share (the existing fields keep their meaning; the new keys are absent without the switch) and
shows them in GET /v1/status ("telemetry" block) and on the status page.  The full per-request line (rows / union histograms, tier shares, bytes, caps)
is the engine's stderr line "strata telemetry: ..."; tools/pancake/telemetry_parse.py reads it.  No GPU, no engine: pure functions over history rows.
"""
from __future__ import annotations

import os
import statistics

KEYS = ("union_mean", "cpu_critical_pct")


def switch_on(env=None) -> bool:
    v = (os.environ if env is None else env).get("STRATA_TELEMETRY", "")
    try:
        return int(str(v).strip() or "0") != 0
    except ValueError:
        return False


def has_data(row) -> bool:
    return any(isinstance(row.get(k), (int, float)) for k in KEYS)


def block(history, status_lock=None, env=None):
    """The "telemetry" block of GET /v1/status: None when the switch is off and no request carried the fields (the status keeps its old shape)."""
    if status_lock is not None:
        with status_lock:
            rows = list(history)
    else:
        rows = list(history)
    have = [r for r in rows if has_data(r)]
    on = switch_on(env)
    if not on and not have:
        return None
    out = {"enabled": on, "requests_with_data": len(have), "last": None, "mean": None}
    if have:
        last = have[-1]
        out["last"] = {"union_mean": last.get("union_mean"), "cpu_critical_pct": last.get("cpu_critical_pct"),
                       "hit_rate": last.get("hit_rate"), "pcie_share": last.get("pcie_share")}
        out["mean"] = {k: round(statistics.fmean(r[k] for r in have if isinstance(r.get(k), (int, float))), 2)
                       for k in KEYS if any(isinstance(r.get(k), (int, float)) for r in have)}
    return out
