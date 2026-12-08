#!/usr/bin/env python3
"""varsplit.py - how much of the run-to-run spread is BETWEEN engine starts (box state) and how much WITHIN one start?  (MEASURED)

    python3 varsplit.py RESDIR [--min-passes 2] [--drop-first] [--json out.json]

Reads the "rep" lines of the stage stdout files ("rep 0 <arm>  short 112.4 short 110.3 edit 115.0 ... longdec32k 70.0/2309p 31410t ...").
One rep line = one engine start of one arm; a case that appears k times in the line has k passes in that start.
Per (file, arm, case, metric) with >= 2 starts and >= --min-passes passes per start:
  within  : pooled SD of the passes around their own start mean (first pass dropped with --drop-first: it is the cold pass)
  between : SD of the start means
  design effect check: var(start mean of k passes) = between_true^2 + within^2 / k
Robust view: the same with starts whose mean is >8.75% (SLOW_START) off the arm median dropped, and how many were dropped.
Metrics: decode tok/s of short / edit / longdec*, prefill tok/s ("p" value) of longdec* / long*.
"""
import argparse
import glob
import json
import math
import os
import re
import statistics as S

REP = re.compile(r"^rep \d+ (\S+)\s+(.*?)\s+foreign CPU")
TOK = re.compile(r"(short|edit|long\w*)\s+([\d.]+)(?:/([\d.]+)p)?(?:\s+(\d+)t)?")


def parse_rep(line):
    m = REP.match(line)
    if not m:
        return None
    arm, body = m.group(1), m.group(2)
    vals = {}
    for t in TOK.finditer(body):
        case, dec, pf = t.group(1), float(t.group(2)), t.group(3)
        if case.startswith("long") and not case.startswith("longdec") and pf is None:
            vals.setdefault((case, "prefill"), []).append(dec)   # prefill-only case printed as one number
            continue
        vals.setdefault((case, "decode"), []).append(dec)
        if pf is not None:
            vals.setdefault((case, "prefill"), []).append(float(pf))
    return arm, vals


def sd(xs):
    return S.stdev(xs) if len(xs) > 1 else 0.0


def analyse_file(path, min_passes, drop_first):
    per = {}   # (arm, case, metric) -> [ [pass values of start 1], [start 2] ...]
    for line in open(path, errors="replace"):
        r = parse_rep(line)
        if not r:
            continue
        arm, vals = r
        if arm == "warmup":
            continue
        for key, xs in vals.items():
            per.setdefault((arm,) + key, []).append(xs)
    out = []
    for key, starts in per.items():
        ss = [(s[1:] if drop_first and len(s) > 1 else s) for s in starts]
        ss = [s for s in ss if len(s) >= min_passes]
        if len(ss) < 2:
            continue
        means = [S.mean(s) for s in ss]
        med = S.median(means)
        keep = [i for i, m in enumerate(means) if abs(m / med - 1) <= 0.0875]
        def pooled(idx):
            num = sum((len(ss[i]) - 1) * sd(ss[i]) ** 2 for i in idx)
            den = sum(len(ss[i]) - 1 for i in idx)
            return math.sqrt(num / den) if den else 0.0
        allidx = list(range(len(ss)))
        k = S.mean(len(s) for s in ss)
        out.append({"file": os.path.basename(path), "arm": key[0], "case": key[1], "metric": key[2], "starts": len(ss),
                    "passes": round(k, 1), "mean": med,
                    "within_cv": 100 * pooled(allidx) / med if med else 0, "between_cv": 100 * sd(means) / med if med else 0,
                    "kept_starts": len(keep),
                    "within_cv_rob": 100 * pooled(keep) / med if keep and med else 0,
                    "between_cv_rob": 100 * sd([means[i] for i in keep]) / med if len(keep) > 1 and med else 0})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("res")
    ap.add_argument("--min-passes", type=int, default=2)
    ap.add_argument("--drop-first", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(os.path.join(a.res, "*.stdout"))):
        rows += analyse_file(f, a.min_passes, a.drop_first)
    print("rows (file, arm, case, metric): %d" % len(rows))
    for metric in ("decode", "prefill"):
        for grp, sel in (("ALL starts", lambda r: True),):
            rs = [r for r in rows if r["metric"] == metric]
            if not rs:
                continue
            w = S.median(r["within_cv"] for r in rs)
            b = S.median(r["between_cv"] for r in rs)
            wr = S.median(r["within_cv_rob"] for r in rs)
            br = S.median(r["between_cv_rob"] for r in rs)
            dropped = sum(r["starts"] - r["kept_starts"] for r in rs)
            tot = sum(r["starts"] for r in rs)
            print("%-8s n=%3d rows | median CV%%: within-start %.2f, between-start %.2f (ratio %.1fx) | after dropping slow-regime starts (%d of %d starts): within %.2f, between %.2f (ratio %.1fx)" % (
                metric, len(rs), w, b, b / w if w else 0, dropped, tot, wr, br, br / wr if wr else 0))
    byfile = {}
    for r in rows:
        byfile.setdefault(r["file"], []).append(r)
    print()
    print("%-26s %5s %6s %6s %7s %7s" % ("file", "rows", "pass", "start", "w-CV%%", "b-CV%%"))
    for f, rs in sorted(byfile.items()):
        print("%-26s %5d %6.1f %6.1f %7.2f %7.2f" % (f, len(rs), S.mean(r["passes"] for r in rs), S.mean(r["starts"] for r in rs),
                                                     S.median(r["within_cv"] for r in rs), S.median(r["between_cv"] for r in rs)))
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
