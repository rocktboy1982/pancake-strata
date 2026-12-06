#!/usr/bin/env python3
"""ink_q8t_report.py SCREEN.csv [--noop "arm arm"] [--lens "4096 32768"] [--gain-pct 3.0] -> the report of the plain-decode phase of stage inkq8screen (stdlib only).

CSV columns: arm,len,rep,rc,prefill_ppts,prefill_s,decode_tps,decode_s,kv,raw.  Per (arm, length): MEDIAN decode tok/s over the rows with rc 0, min-max, n; the change against the CONTROL = mean of the medians of
'stock' and 'stocklate' (the stock arm and its late repeat).  Rules printed with the table (PROPOSED, UNVERIFIED thresholds: no accuracy or speed margin exists for the Q8 trunk):
  - drift: |stocklate / stock - 1| per length; above 5 % the verdict of that length is ORDER EFFECT (a change is judged against the mean of both anyway, and marked '?')
  - noise: the larger of the control drift and the arm's own (max - min) / median; a change inside the noise is marked '~' (no gain claimed)
  - GAIN: median decode >= +gain-pct % over the control AND above the noise, at EVERY length of --lens (default the first two measured lengths, 4096 and 32768); the longer lengths are printed, not gated
Output lines the later stages read:  KL_ARMS=a b   (the GAIN arms)   GAIN_ARMS=a b   (same)   NOOP_ARMS=a b   (arms the screen script found identical to a twin: skipped, not measured)
"""
import argparse
import csv
import statistics
import sys

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--noop", default="")
ap.add_argument("--lens", default="")
ap.add_argument("--gain-pct", type=float, default=3.0)
a = ap.parse_args()

rows = {}
for r in csv.DictReader(open(a.csv, newline="")):
    if r.get("rc") != "0" or not r.get("decode_tps"):
        continue
    rows.setdefault((r["arm"], int(r["len"])), []).append((float(r["decode_tps"]), float(r["prefill_ppts"] or 0)))
arms_seen = []
for (arm, _l) in rows:
    if arm not in arms_seen:
        arms_seen.append(arm)
lens = sorted({l for (_a, l) in rows})
gate_lens = [int(x) for x in a.lens.split()] if a.lens else lens[:2]


def med(arm, l, k=0):
    v = [x[k] for x in rows.get((arm, l), [])]
    return statistics.median(v) if v else None


def rng(arm, l):
    v = [x[0] for x in rows.get((arm, l), [])]
    return (max(v) - min(v)) / statistics.median(v) * 100 if len(v) > 1 else 0.0


ctl, drift = {}, {}
for l in lens:
    s, t = med("stock", l), med("stocklate", l)
    if s and t:
        ctl[l] = (s + t) / 2
        drift[l] = abs(t / s - 1) * 100
    elif s:
        ctl[l] = s
        drift[l] = 0.0
order = ["stock", "stocklate", "q8trunk", "q8qkv", "q8unembed", "q8both"]
names = [n for n in order if n in arms_seen] + [n for n in arms_seen if n not in order]
out = []
out.append("plain decode (--draft off, native bench, fresh process per run): median tok/s per length, change vs the mean of stock and stocklate")
out.append("%-10s" % "arm" + "".join(" %22s" % ("decode@%d" % l) for l in lens) + "   n")
gain = []
for n in names:
    cells, ok, seen = [], True, 0
    for l in lens:
        m = med(n, l)
        if m is None or l not in ctl:
            cells.append("%22s" % "n/a")
            if l in gate_lens:
                ok = False
            continue
        pc = (m / ctl[l] - 1) * 100
        noise = max(drift.get(l, 0.0), rng(n, l))
        mark = "" if n in ("stock", "stocklate") else ("~" if abs(pc) <= noise else ("?" if drift.get(l, 0.0) > 5 else " "))
        cells.append("%22s" % ("%.1f (%+.1f%%)%s" % (m, pc, mark)))
        seen += 1
        if l in gate_lens and not (pc >= a.gain_pct and pc > noise):
            ok = False
    cnt = len(rows.get((n, lens[0]), [])) if lens else 0
    out.append("%-10s" % n + "".join(" " + c for c in cells) + "   %d" % cnt)
    if ok and seen and n not in ("stock", "stocklate", "stock2", "stockbin"):
        gain.append(n)
out.append("prefill (for the record: the Q8 trunk acts on <= 16-row steps only, prefill must not move): median ppts")
for n in names:
    out.append("%-10s" % n + "".join(" %22s" % ("%.0f" % med(n, l, 1) if med(n, l, 1) else "n/a") for l in lens))
out.append("CONTROL DRIFT stock vs stocklate > 5%%:%s" % ("".join(" L%d:%.1f%%" % (l, d) for l, d in drift.items() if d > 5) or " none"))
out.append("GAIN rule (PROPOSED): median decode >= +%.1f%% over the control mean and above the noise at every gate length %s" % (a.gain_pct, gate_lens))
noop = [x for x in a.noop.split() if x]
out.append("NOOP_ARMS=" + " ".join(noop))
out.append("GAIN_ARMS=" + " ".join(gain))
out.append("KL_ARMS=" + " ".join(gain))
print("\n".join(out))
sys.exit(0)
