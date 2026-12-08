#!/usr/bin/env python3
"""dg_verdict.py - decision-grade verdict of ONE screen: KEEP-CANDIDATE / DROP / NEEDS-MORE per arm, with an interval, from an abtest jsonl.  stdlib only.

    python3 dg_verdict.py JSONL [--base base] [--late base-late] [--boot 4000] [--seed 7] [--thr 5] [--thr-prefill 10] [--floor -3] [--json out.json]
    python3 dg_verdict.py selftest

Rule = the owner's decision-grade rule (feedback-decision-grade-testing.md): KEEP-CANDIDATE if the best case is >= +5% (prefill cases >= +10%) and no case is worse than -3%.
This tool adds the INTERVAL so the word is exact, not a point reading (PROPOSED reading of the rule; the thresholds are options):
  KEEP-CANDIDATE : best case point >= thr AND its interval lower bound > 0 AND every case point >= floor
  DROP           : best case interval upper bound < thr (it cannot reach the bar)  OR  some case interval upper bound < floor (clearly worse)
  NEEDS-MORE     : everything else (the interval straddles the bar): the message says how many MORE starts of that arm halve the width (width ~ 1/sqrt(n))
Cases / metrics: short, edit -> decode tok/s; longdec* -> decode tok/s AND (case name + ".pf") the cold prefill tok/s of its prompt; long* -> prompt tok/s.
Units of the statistic (MEASURED reason in README-ft.txt: between-start spread of a healthy box is 0.4% on prefill, 1-3% on decode):
  * SEPARATE STARTS  : unit = one start of the arm; reference = mean of the base starts of the same round (and base-late when present: the bracket); per-start value =
                       MEDIAN of its passes (pass 0 dropped when a start has >= 3 passes: the cold pass), ratio = arm / reference.
  * INTERLEAVED START (records with "interleaved": true, one engine_start_id for both arms): unit = one PASS pair (same start, same pass index): ratio = arm / base of that pass.
Interval: percentile bootstrap of the mean log-ratio over the units (resampling units), 95%.  Discarded regime starts (record regime.discarded) are ignored.
"""
import argparse
import json
import math
import random
import statistics as S
import sys


def metric_keys(case):
    if case.startswith("longdec"):
        return [(case, "decode_tps"), (case + ".pf", "prompt_tps")]
    if case.startswith("long"):
        return [(case, "prompt_tps")]
    return [(case, "decode_tps")]


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def per_start(rec):
    """{(case_metric): [values by pass order]}"""
    byc = {}
    for r in rec.get("rows", []):
        for ck, field in metric_keys(r["case"]):
            if r.get(field) is not None:
                byc.setdefault(ck, []).append((r.get("pass", 0), r[field]))
    out = {}
    for ck, xs in byc.items():
        xs.sort(key=lambda t: t[0])
        out[ck] = [v for _, v in xs]
    return out


def start_value(vals):
    if len(vals) >= 3:
        vals = vals[1:]   # the cold first pass
    return S.median(vals) if len(vals) >= 3 else S.mean(vals)   # median: one stalled request (short 28.5 tok/s in a 98 tok/s start, 12-06 07:00) must not move a start


def usable(recs):
    out = []
    for r in recs:
        if (r.get("regime") or {}).get("discarded"):
            continue
        out.append(r)
    # the LAST attempt of a (rep, arm) stands
    last = {}
    for r in out:
        last[(r.get("rep"), r["arm"], r.get("engine_start_id"))] = r
    return list(last.values())


def units(recs, arm, base, late):
    """{case_metric: [log ratios]}"""
    res = {}
    A = [r for r in recs if r["arm"] == arm]
    B = [r for r in recs if r["arm"] in (base, late)]
    for ra in A:
        if ra.get("interleaved"):
            rb = next((r for r in recs if r["arm"] == base and r.get("engine_start_id") == ra.get("engine_start_id")), None)
            if rb is None:
                continue
            va, vb = per_start(ra), per_start(rb)
            for ck in va:
                if ck in vb:
                    n = min(len(va[ck]), len(vb[ck]))
                    xs = list(zip(va[ck][:n], vb[ck][:n]))
                    if n >= 3:
                        xs = xs[1:]
                    for x, y in xs:
                        if x > 0 and y > 0:
                            res.setdefault(ck, []).append(math.log(x / y))
            continue
        refs = [r for r in B if r.get("rep") == ra.get("rep") and not r.get("interleaved")] or [r for r in B if not r.get("interleaved")]
        va = per_start(ra)
        vr = [per_start(r) for r in refs]
        for ck, xs in va.items():
            rv = [start_value(v[ck]) for v in vr if ck in v and v[ck]]
            if rv and xs:
                res.setdefault(ck, []).append(math.log(start_value(xs) / S.mean(rv)))
    return res


def boot_ci(xs, n, rng):
    if len(xs) < 2:
        return None
    m = [S.mean(rng.choice(xs) for _ in xs) for _ in range(n)]
    m.sort()
    return m[int(0.025 * n)], m[int(0.975 * n)]


def pct(l):
    return 100.0 * (math.exp(l) - 1.0)


def judge(res, thr, thr_pf, floor, n_boot, seed, floor_pct=None):
    rng = random.Random(seed)
    cases = {}
    for ck, xs in res.items():
        ci = boot_ci(xs, n_boot, rng)
        pt = pct(S.mean(xs))
        cases[ck] = {"n_units": len(xs), "pct": pt, "lo": pct(ci[0]) if ci else None, "hi": pct(ci[1]) if ci else None}
        if ci is None and floor_pct:   # one unit (a one-start screen): the stored noise floor of the pack stands in for the interval (same convention as pf_verdict: +-2 x floor)
            cases[ck]["lo"], cases[ck]["hi"] = pt - 2 * floor_pct, pt + 2 * floor_pct
            cases[ck]["floor_used"] = floor_pct
    if not cases:
        return "NEEDS-MORE", cases, "no paired data"
    def bar(ck):
        return thr_pf if (ck.endswith(".pf") or (ck.startswith("long") and not ck.startswith("longdec"))) else thr
    best = max(cases, key=lambda c: cases[c]["pct"] - bar(c))
    b = cases[best]
    if b["lo"] is None:
        return "NEEDS-MORE", cases, "fewer than 2 units for %s: one more start of the arm gives the interval" % best
    for ck, c in cases.items():
        if c["hi"] is not None and c["hi"] < floor:
            return "DROP", cases, "case %s is clearly worse: %+.1f%% [%+.1f, %+.1f] (upper bound below %g%%)" % (ck, c["pct"], c["lo"], c["hi"], floor)
    if b["hi"] < bar(best):
        return "DROP", cases, "best case %s %+.1f%% [%+.1f, %+.1f] cannot reach +%g%%" % (best, b["pct"], b["lo"], b["hi"], bar(best))
    worst_ok = all(c["pct"] >= floor for c in cases.values())
    if b["pct"] >= bar(best) and b["lo"] > 0 and worst_ok:
        return "KEEP-CANDIDATE", cases, "best case %s %+.1f%% [%+.1f, %+.1f] >= +%g%%, no case below %g%%" % (best, b["pct"], b["lo"], b["hi"], bar(best), floor)
    width = b["hi"] - b["lo"]
    gap = max(abs(b["pct"] - bar(best)), 0.1)
    more = max(1, int(math.ceil(b["n_units"] * max(0.0, (width / 2.0 / gap) ** 2 - 1.0)))) if width > 0 else 1
    return "NEEDS-MORE", cases, "best case %s %+.1f%% [%+.1f, %+.1f] straddles +%g%%: about %d more unit(s) would separate it (width ~ 1/sqrt(n); ESTIMATE)" % (
        best, b["pct"], b["lo"], b["hi"], bar(best), more)


def run(path, base, late, n_boot, seed, thr, thr_pf, floor, floor_pct=None):
    recs = usable(load(path))
    arms = []
    for r in recs:
        if r["arm"] not in arms and r["arm"] not in (base, late, "warmup"):
            arms.append(r["arm"])
    out = {}
    for arm in arms:
        v, cases, why = judge(units(recs, arm, base, late), thr, thr_pf, floor, n_boot, seed, floor_pct)
        out[arm] = {"verdict": v, "why": why, "cases": cases}
    return out


def selftest():
    rng = random.Random(3)

    def rec(arm, rep, vals_by_case, start="s", il=False, base_pass=None):
        rows = []
        for c, vs in vals_by_case.items():
            for k, v in enumerate(vs):
                row = {"case": c, "pass": k}
                row["prompt_tps" if c.startswith("long") and not c.startswith("longdec") else "decode_tps"] = v
                if c.startswith("longdec"):
                    row["prompt_tps"] = 2000.0
                rows.append(row)
        d = {"arm": arm, "rep": rep, "rows": rows, "engine_start_id": start}
        if il:
            d["interleaved"] = True
        return d

    def noisy(m, sd, n=4):
        return [m * (1 + rng.gauss(0, sd)) for _ in range(n)]
    import tempfile
    import os
    tmp = tempfile.mkdtemp()
    p = os.path.join(tmp, "a.jsonl")
    rows = []
    for rep in range(2):   # separate starts: base, gain +8%, flat, loss -10%, then base-late
        rows.append(rec("base", rep, {"short": noisy(100, 0.01), "edit": noisy(100, 0.01)}, "b%d" % rep))
        rows.append(rec("gain", rep, {"short": noisy(108, 0.01), "edit": noisy(103, 0.01)}, "g%d" % rep))
        rows.append(rec("flat", rep, {"short": noisy(100, 0.01), "edit": noisy(100.5, 0.01)}, "f%d" % rep))
        rows.append(rec("loss", rep, {"short": noisy(90, 0.01), "edit": noisy(99, 0.01)}, "l%d" % rep))
        rows.append(rec("base-late", rep, {"short": noisy(100, 0.01), "edit": noisy(100, 0.01)}, "bl%d" % rep))
    open(p, "w").write("\n".join(json.dumps(r) for r in rows))
    out = run(p, "base", "base-late", 2000, 1, 5, 10, -3)
    assert out["gain"]["verdict"] == "KEEP-CANDIDATE", out["gain"]
    assert out["flat"]["verdict"] == "DROP", out["flat"]
    assert out["loss"]["verdict"] == "DROP" and "worse" in out["loss"]["why"], out["loss"]
    # interleaved: same start, pass pairs
    rows = []
    rows.append(rec("base", 0, {"short": noisy(100, 0.005, 6)}, "S1", il=True))
    rows.append(rec("fast", 0, {"short": noisy(112, 0.005, 6)}, "S1", il=True))
    open(p, "w").write("\n".join(json.dumps(r) for r in rows))
    out = run(p, "base", "base-late", 2000, 1, 5, 10, -3)
    assert out["fast"]["verdict"] == "KEEP-CANDIDATE", out["fast"]
    # one unit only -> NEEDS-MORE
    rows = [rec("base", 0, {"short": [100.0, 100.0, 100.0]}, "b"), rec("x", 0, {"short": [107.0, 107.0, 107.0]}, "x")]
    open(p, "w").write("\n".join(json.dumps(r) for r in rows))
    out = run(p, "base", "base-late", 500, 1, 5, 10, -3)
    assert out["x"]["verdict"] == "NEEDS-MORE", out["x"]
    print("dg_verdict selftest OK")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        return selftest()
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--base", default="base")
    ap.add_argument("--late", default="base-late")
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--thr", type=float, default=5.0)
    ap.add_argument("--thr-prefill", type=float, default=10.0)
    ap.add_argument("--floor", type=float, default=-3.0)
    ap.add_argument("--floor-pct", type=float, help="noise floor (%%) of the pack for arms with ONE unit (a one-start screen): interval = point +- 2 x floor (get it from pf_noise.py)")
    ap.add_argument("--json")
    a = ap.parse_args()
    out = run(a.jsonl, a.base, a.late, a.boot, a.seed, a.thr, a.thr_prefill, a.floor, a.floor_pct)
    for arm, v in out.items():
        print("%-18s %-15s %s" % (arm, v["verdict"], v["why"]))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
