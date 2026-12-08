#!/usr/bin/env python3
"""cmp_report.py - the answer table of spec 1010 / 1011 (stock v0.2.23 against the pancake positives build).

    python3 cmp_report.py RESULTS.jsonl [--stock stock,stock-late] [--pan pancake,pancake-late] [--drift 5]

Reads the abtest rows (decode tok/s, prompt tok/s) and, for the time to first token, the per-start engine logs next to the jsonl
(RESULTS/<arm>-r<rep>-a<attempt>.engine.log, the line 'strata serve: prompt N tokens = R reused + F read in X ms (...)': X is the prompt phase, so
ttft_ms = X, to within one decode step).  Only the last START of an arm that was not discarded by the regime canary counts.  Pure reader, no box access.
Per case: cold = first request of the case, warm = the second identical one (prompt cache hit; short and edit only).
"""
import argparse, json, os, re, sys
from collections import defaultdict

SERVE = re.compile(r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\S+) read in (\d+) ms \(([\d.]+) tok/s\), (\d+) generated in (\d+) ms \(([\d.]+) tok/s\)")


def starts(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line.startswith("{"):
            continue
        r = json.loads(line)
        if r.get("arm") == "warmup" or (r.get("regime") or {}).get("discarded") or not r.get("rows"):
            continue
        out[r["arm"]] = r          # the last kept start of the arm
    return out


def engine_ms(rec, work):
    p = os.path.join(work, f"{rec['arm']}-r{rec['rep']}-a{rec['attempt']}.engine.log")
    if not os.path.exists(p):
        return None
    m = [SERVE.search(x) for x in open(p, errors="replace")]
    m = [x for x in m if x]
    n = len(rec["rows"])
    return [int(x[4]) for x in m[-n:]] if len(m) >= n else None


def table(rec, work):
    """{(case, 'cold'|'warm'): dict(dec, ttft, ptps, prompt, approx)}"""
    ms = engine_ms(rec, work)
    seen, res = defaultdict(int), {}
    for i, r in enumerate(rec["rows"]):
        k = (r["case"], "cold" if seen[r["case"]] == 0 else "warm")
        seen[r["case"]] += 1
        approx = ms is None
        ttft = ms[i] if ms else (r["prompt"] / r["prompt_tps"] * 1000 if r["prompt_tps"] and k[1] == "cold" else None)
        res[k] = dict(dec=r["decode_tps"], ttft=ttft, ptps=r["prompt_tps"], prompt=r["prompt"], approx=approx, accept=r.get("accept"))
    return res


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def pct(a, b):
    return None if a is None or b is None or b == 0 else (a / b - 1) * 100


def fmt(x, p=1, s=""):
    return "   n/a" if x is None else f"{x:{6 + p}.{p}f}{s}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--stock", default="stock,stock-late")
    ap.add_argument("--pan", default="pancake,pancake-late")
    ap.add_argument("--drift", type=float, default=5.0)
    ap.add_argument("--fast-prefill", type=float, default=880.0, help="cold long3k prompt tok/s of a fast-regime start")
    a = ap.parse_args()
    work = os.path.splitext(a.jsonl)[0]
    S = starts(a.jsonl)
    sn, pn = a.stock.split(","), a.pan.split(",")
    miss = [x for x in sn + pn if x not in S]
    if miss:
        print("MISSING arms (failed, discarded or not run):", ", ".join(miss))
    T = {x: table(S[x], work) for x in sn + pn if x in S}
    for x in T:
        reg = S[x].get("regime") or {}
        fast = reg.get("prefill")
        flag = "" if fast is None else ("FAST" if not reg.get("slow") else "SLOW (kept after retries: MUDDY)")
        print(f"start {x:14s} attempt {S[x]['attempt']} clean={S[x]['clean']} regime prefill={fast} {flag}  engine-ms={'yes' if not any(v['approx'] for v in T[x].values()) else 'NO (ttft approximated from prompt tok/s, cold only)'}")
    cases = []
    for t in T.values():
        for k in t:
            if k not in cases:
                cases.append(k)
    print()
    print(f"{"case":16s}{"metric":12s}" + "".join(f"{x:>14s}" for x in sn + pn) + f"{'stock mean':>12s}{'pancake mean':>14s}{'gain':>9s}   drift stock/pancake (late vs first)")
    muddy = False
    for k in cases:
        for metric, lab, lower in (("dec", "decode t/s", False), ("ttft", "ttft ms", True), ("ptps", "prompt t/s", False)):
            if metric == "ptps" and not (k[0].startswith("long") or k[1] == "cold"):
                continue
            vals = {x: T[x].get(k, {}).get(metric) for x in T}
            ms_, mp = mean([vals.get(x) for x in sn]), mean([vals.get(x) for x in pn])
            g = pct(mp, ms_)
            if g is not None and lower:
                g = -g                      # report as a gain: lower ttft = positive
            d = []
            for grp in (sn, pn):
                dd = pct(vals.get(grp[1]) if len(grp) > 1 else None, vals.get(grp[0]))
                d.append(dd)
                if dd is not None and abs(dd) > a.drift:
                    muddy = True
            row = f"{k[0] + " " + k[1]:16s}{lab:12s}" + "".join(fmt(vals.get(x), 1).rjust(14) for x in sn + pn)
            row += fmt(ms_, 1).rjust(12) + fmt(mp, 1).rjust(14) + (fmt(g, 1, "%").rjust(9)) + "   " + "/".join("n/a" if x is None else f"{x:+.1f}%" for x in d)
            print(row)
    fastlong = [S[x].get("regime", {}).get("prefill") for x in T]
    slow = [x for x in T if (S[x].get("regime") or {}).get("slow")]
    print()
    print("gain = pancake mean against stock mean, positive = pancake better (ttft: lower is better, sign flipped). The text of the lossy arm differs by design (ECAP).")
    if slow or muddy:
        print(f"VERDICT: MUDDY ({'slow-regime start(s): ' + ', '.join(slow) if slow else ''}{'; ' if slow and muddy else ''}{'drift above %g%% between a first start and its late repeat' % a.drift if muddy else ''}): run the stage again, judge only fast clean pairs.")
    else:
        print("VERDICT: fast regime, drift within %g%%: the gains above are readable (one start per arm: a screen, not a confirm)." % a.drift)


if __name__ == "__main__":
    sys.exit(main())
