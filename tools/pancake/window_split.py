#!/usr/bin/env python3
"""window_split.py - where the host time of a decode round goes, from an engine log.  Read-only, no engine, no GPU.

    python tools/pancake/window_split.py ENGINE_LOG [ENGINE_LOG ...] [--include-prompt] [--min-t N] [--by-request] [--json]

Two sources in the log, used in this order:

  1. `strata window split: w=N T=.. tok=.. pw=.. period=.. head=.. ...` lines: one per serial decode round, printed at the request's end when the
     engine ran with STRATA_WINDOW_SPLIT=1 (engine/include/strata/core/window_split.hpp).  The table is ms per round by part: median, p90, mean,
     and the share of the round (median of the part over median of the period, and mean over mean).  Rounds with pw=1 (the first or merged
     window, which carries prompt rows) are left out unless --include-prompt.
  2. Without those lines, the `strata decode timing:` lines (STRATA_DECODE_TIMING=1): one line per request, per-window AVERAGES, so the table has
     one row per request and no median / p90 across windows.  It says so.

Parts of a round (all host steady_clock, ms; period = sum of head, presync, adapt, pre, run, commit, draft, join, tail):
    head presync adapt pre      before the window starts (token hand-over, window build + keep_sync, adaptive tier wait, ECAP / K-V / bandit set-up)
    run                         window start to verdict = wait + pool + stage + rest
      wait                      host waited for the GPU to reach a layer's doorbell (Verifier::ms_wait)
      pool                      per-layer host work = plan + actq + jobs + cpu (CPU expert compute and its waiting)
      stage                     staging before the launch, PLE gather
      rest                      run minus the three: launch call, the wait after the last layer, acceptance on the host
    commit draft join tail      after the verdict: commit / emit, next draft, adaptive tier join, bookkeeping
`between` = period - run: host time spent outside the verify window.  It is NOT all GPU idle: the MTP / DFlash2 draft runs kernels on the GPU.
Whether the GPU is idle in `run` (between layers' kernels, after the last layer) cannot be seen from host stamps: that is what the GPU profile
(gpuprof2) measures; this table says which host part could be responsible.

Tests: python -m pytest -q tools/pancake/test_window_split.py
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys

SPLIT_RE = re.compile(r"strata window split: w=(\d+) (.*)$")
HEAD_RE = re.compile(r"strata window split: (\d+) windows kept")
KV_RE = re.compile(r"([A-Za-z_]+)=(-?\d+(?:\.\d+)?)")
TIMING_RE = re.compile(
    r"strata decode timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window = "
    r"adapt wait ([\d.]+) \+ verify ([\d.]+) \(GPU-reach wait ([\d.]+) \+ per-layer host ([\d.]+) "
    r"\[plan ([\d.]+) actq ([\d.]+) jobs ([\d.]+) CPU ([\d.]+)\] \+ stage ([\d.]+)\) \+ commit/emit ([\d.]+) \+ "
    r"draft ([\d.]+) \+ adapt join ([\d.]+) \+ other ([\d.]+)")

# order the table is printed in; (key, indent level)
PARTS = [("head", 0), ("presync", 0), ("adapt", 0), ("pre", 0), ("run", 0), ("wait", 1), ("pool", 1), ("plan", 2), ("actq", 2), ("jobs", 2),
         ("cpu", 2), ("stage", 1), ("rest", 1), ("commit", 0), ("draft", 0), ("join", 0), ("tail", 0)]
SUM_KEYS = ["head", "presync", "adapt", "pre", "run", "commit", "draft", "join", "tail"]


def percentile(vals, q):
    """Linear-interpolated percentile (q in 0..100) of a non-empty list."""
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * q / 100.0
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def parse_split(lines):
    """Rounds from `strata window split:` lines: list of dicts of floats (T, tok, pw and every part)."""
    rounds = []
    for ln in lines:
        m = SPLIT_RE.search(ln)
        if not m:
            continue
        d = {k: float(v) for k, v in KV_RE.findall(m.group(2))}
        d["w"] = float(m.group(1))
        if "run" in d and "period" in d:
            rounds.append(d)
    return rounds


def parse_split_requests(lines):
    """Rounds grouped by request: the engine prints a `N windows kept` header, then that request's rounds (list of lists of dicts)."""
    reqs, cur = [], None
    for ln in lines:
        if HEAD_RE.search(ln):
            cur = []
            reqs.append(cur)
            continue
        r = parse_split([ln])
        if r:
            if cur is None:
                cur = []
                reqs.append(cur)
            cur.append(r[0])
    return [r for r in reqs if r]


def by_request_table(reqs, include_prompt=False, min_t=0):
    """One row per request: rounds, T mean, medians of period / run / wait / cpu / between, between as a share of the period (median over median)."""
    out = [f"{'req':>4}{'rounds':>8}{'T':>6}{'tok':>6}{'period':>9}{'run':>9}{'wait':>9}{'cpu':>9}{'between':>9}{'between%':>10}"]
    for i, rounds in enumerate(reqs):
        res = summarize(rounds, include_prompt, min_t)
        if res is None:
            continue
        pm = res["period"]["median"]
        out.append(f"{i:>4}{res['rounds']:>8}{res['T_mean']:>6.2f}{res['tokens_per_round']:>6.2f}{pm:>9.2f}{res['run']['median']:>9.2f}"
                   f"{res['wait']['median']:>9.2f}{res['cpu']['median']:>9.2f}{res['between']['median']:>9.2f}"
                   f"{(100 * res['between']['median'] / pm if pm else 0):>9.1f}%")
    return "\n".join(out)


def parse_timing(lines):
    """Per-request averages from `strata decode timing:` lines (the serial format; the pipeline format has another order and is skipped)."""
    out = []
    for ln in lines:
        m = TIMING_RE.search(ln)
        if not m:
            continue
        g = [float(x) for x in m.groups()]
        n, avg_t, tok, total, adapt, verify, wait, pool, plan, actq, jobs, cpu, stage, commit, draft, join, other = g
        out.append({"windows": n, "T": avg_t, "tok": tok, "period": total, "adapt": adapt, "run": verify, "wait": wait, "pool": pool,
                    "plan": plan, "actq": actq, "jobs": jobs, "cpu": cpu, "stage": stage, "rest": verify - wait - pool - stage,
                    "commit": commit, "draft": draft, "join": join, "tail": other, "head": 0.0, "presync": 0.0, "pre": 0.0})
    return out


def summarize(rounds, include_prompt=False, min_t=0):
    """{part: {median, p90, mean, n}} plus 'between' and 'period'; rounds with pw=1 or T < min_t are dropped."""
    use = [r for r in rounds if (include_prompt or not r.get("pw", 0)) and r.get("T", 0) >= min_t]
    if not use:
        return None
    for r in use:
        if "between" not in r:
            r["between"] = r["period"] - r["run"]
    res = {"rounds": len(use), "tokens_per_round": statistics.fmean(r.get("tok", 0.0) for r in use),
           "T_mean": statistics.fmean(r.get("T", 0.0) for r in use)}
    for key in [p for p, _ in PARTS] + ["between", "period"]:
        vals = [r[key] for r in use if key in r]
        if vals:
            res[key] = {"median": statistics.median(vals), "p90": percentile(vals, 90), "mean": statistics.fmean(vals), "n": len(vals)}
    # does the sum of the parts equal the period? (it must: the record is built that way; a gap means a lost stamp)
    res["sum_check_max_abs_ms"] = max(abs(sum(r[k] for k in SUM_KEYS if k in r) - r["period"]) for r in use)
    return res


def render(res, source):
    out = []
    if source == "split":
        out.append(f"window split: {res['rounds']} decode rounds (ms; T mean {res['T_mean']:.2f}, {res['tokens_per_round']:.2f} tokens/round)")
    else:
        out.append(f"decode timing: {res['rounds']} request lines; per-window AVERAGES per request, so median / p90 are across requests; "
                   "head / presync / pre are not in this line (0)")
    out.append(f"{'part':<14}{'median':>9}{'p90':>9}{'mean':>9}{'%period(med)':>14}{'%period(mean)':>15}")
    pm, pa = res["period"]["median"], res["period"]["mean"]
    for key, lvl in PARTS + [("between", 0), ("period", 0)]:
        s = res.get(key)
        if s is None:
            continue
        name = ("  " * lvl) + key
        if key == "between":
            name = "between(=period-run)"
        out.append(f"{name:<14}{s['median']:>9.3f}{s['p90']:>9.3f}{s['mean']:>9.3f}"
                   f"{(100 * s['median'] / pm if pm else 0):>13.1f}%{(100 * s['mean'] / pa if pa else 0):>14.1f}%")
    out.append(f"sum of parts vs period: max abs difference {res['sum_check_max_abs_ms']:.4f} ms")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--include-prompt", action="store_true", help="keep the first / merged windows (pw=1)")
    ap.add_argument("--min-t", type=int, default=0, help="only rounds whose window had at least this many rows")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--by-request", action="store_true", help="also one row per request (medians), in log order: match them to the case order of the run")
    a = ap.parse_args(argv)
    lines = []
    for p in a.logs:
        with open(p, errors="replace") as f:
            lines.extend(f.read().splitlines())
    rounds = parse_split(lines)
    source = "split"
    if not rounds:
        rounds = parse_timing(lines)
        source = "timing"
    if not rounds:
        print("no `strata window split:` or `strata decode timing:` lines in the log (run with STRATA_WINDOW_SPLIT=1 / STRATA_DECODE_TIMING=1)",
              file=sys.stderr)
        return 2
    res = summarize(rounds, a.include_prompt, a.min_t)
    if res is None:
        print("every round was dropped (first/merged windows or --min-t)", file=sys.stderr)
        return 2
    res["source"] = source
    print(json.dumps(res, indent=1) if a.json else render(res, source))
    if a.by_request and source == "split" and not a.json:
        print()
        print(by_request_table(parse_split_requests(lines), a.include_prompt, a.min_t))
    return 0


if __name__ == "__main__":
    sys.exit(main())
