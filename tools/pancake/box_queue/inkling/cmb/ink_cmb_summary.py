#!/usr/bin/env python3
"""ink_cmb_summary.py - summary table of the HTTP stage of the Inkling combination program (stdlib only).

Reads <dir>/<prefix><arm>.json (bench_ink.py output: results[] with point, rep, decode_tps, prefill_tps, ttft_s, error), takes the MEDIAN per (arm, point) over the reps without error, and prints
decode / prefill / TTFT per point with the change against the MEAN of the control arms (--base, default "stock stocklate"; the stock arm and its late repeat).  Rules printed with the table:
  - drift: |stocklate / stock - 1| per point; above 5 % the verdict is ORDER EFFECT (every gain unconfirmed, judged against the mean of both bases anyway)
  - noise: the larger of the stock-vs-stocklate difference and the rep range of the arm; a change inside the noise is marked '~' (no gain claimed)
Usage: python3 -I ink_cmb_summary.py --dir D --prefix inkcmbhttp-SQ-10-dflash2- --arms "stock gqa ..." --out FILE
"""
import argparse
import json
import statistics
from pathlib import Path


def load(d, prefix, arm):
    p = Path(d) / f"{prefix}{arm}.json"
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text())
    except ValueError:
        return None


def agg(doc, metric):
    out = {}
    for r in doc.get("results", []):
        if "error" in r or r.get(metric) is None:
            continue
        out.setdefault(r["point"], []).append(r[metric])
    return {k: (statistics.median(v), min(v), max(v), len(v)) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--base", default="stock stocklate")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    arms = a.arms.split()
    base = a.base.split()
    docs = {m: load(a.dir, a.prefix, m) for m in dict.fromkeys(arms + base)}
    lines = []
    pts = []
    for d in docs.values():
        for r in (d or {}).get("results", []):
            if r["point"] not in pts:
                pts.append(r["point"])
    for metric, title in (("decode_tps", "DECODE tok/s"), ("prefill_tps", "PREFILL tok/s"), ("ttft_s", "TTFT s")):
        ag = {m: agg(d, metric) for m, d in docs.items() if d}
        lines.append(f"\n{title}  (median of reps; [min-max]; % vs the mean of {'+'.join(base)}; '~' = inside the noise)")
        lines.append(f"{'arm':16s} " + " ".join(f"{p:>26s}" for p in pts))
        for m in arms:
            if m not in ag:
                lines.append(f"{m:16s} (no result: arm failed, was INERT, or has not run)")
                continue
            cells = []
            for p in pts:
                if p not in ag[m]:
                    cells.append(f"{'-':>26s}")
                    continue
                med, lo, hi, n = ag[m][p]
                bv = [ag[b][p][0] for b in base if b in ag and p in ag[b]]
                if not bv:
                    cells.append(f"{med:8.2f} [{lo:.1f}-{hi:.1f}]".rjust(26))
                    continue
                bm = sum(bv) / len(bv)
                pct = (med / bm - 1) * 100 if bm else 0.0
                drift = (abs(bv[0] / bv[-1] - 1) * 100) if len(bv) > 1 and bv[-1] else 0.0
                rng = (hi - lo) / med * 100 if med else 0.0
                noise = max(drift, rng / 2)
                mark = "~" if abs(pct) <= noise else " "
                cells.append(f"{med:8.2f} [{lo:.1f}-{hi:.1f}] {pct:+5.1f}%{mark}".rjust(26))
            lines.append(f"{m:16s} " + " ".join(cells))
    lines.append("\nCONTROL DRIFT (stocklate vs stock, decode tok/s per point):")
    ag = {m: agg(d, "decode_tps") for m, d in docs.items() if d}
    if "stock" in ag and "stocklate" in ag:
        worst = 0.0
        for p in pts:
            if p in ag["stock"] and p in ag["stocklate"]:
                dd = (ag["stocklate"][p][0] / ag["stock"][p][0] - 1) * 100
                worst = max(worst, abs(dd))
                lines.append(f"  {p:>8s}: {dd:+.1f}%")
        lines.append("  VERDICT: " + ("ORDER EFFECT (> 5 %): every gain is unconfirmed" if worst > 5 else "control clean (<= 5 %)"))
    else:
        lines.append("  controls missing: no drift verdict")
    text = "\n".join(lines) + "\n"
    print(text)
    if a.out:
        Path(a.out).write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
