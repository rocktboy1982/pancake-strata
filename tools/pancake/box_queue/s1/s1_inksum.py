#!/usr/bin/env python3
"""s1_inksum.py CSV PLACEMENT_LINES OUTFILE : summary of the Inkling prefill-chunk screen (read-only, stdlib).  CSV columns: arm,len,rep,rc,prefill_ppts,prefill_s,decode_tps,chunk_line,planner_bad,proof,raw.
Per arm and length: mean prefill tok/s of the ok runs (n), the arm vs the MEAN of default and default-late (drift = |late - default| > 5% = ORDER EFFECT), the dispatch-guard chunk the engine printed,
proof (INERT = the printed chunk is not the requested one), AE19 (planner_bad = 1 means 'did not fit' / 'move to the' appeared in a log).  Verdict words PROPOSED: GAIN >= +2% and above the drift, LOSS <= -2%, else FLAT (R13 kill rule)."""
import csv, sys
csvp, plc, outp = sys.argv[1:4]
rows = list(csv.DictReader(open(csvp)))
ok = [r for r in rows if r["rc"] == "0" and r["prefill_ppts"]]
mean = lambda v: sum(v) / len(v) if v else float("nan")
L, bad = [], []
arms = []
for r in rows:
    if r["arm"] not in arms:
        arms.append(r["arm"])
lens = sorted({int(r["len"]) for r in rows})
get = lambda a, n: [float(r["prefill_ppts"]) for r in ok if r["arm"] == a and int(r["len"]) == n]
L.append("== prefill tok/s (mean of ok runs, n) per arm and length; chunk = dispatch-guard value printed by the engine")
for n in lens:
    d, dl = get("default", n), get("default-late", n)
    cm = mean(d + dl) if d else float("nan")
    drift = abs(mean(dl) / mean(d) - 1) * 100 if d and dl else 0.0
    for a in arms:
        v = get(a, n)
        if not v:
            continue
        ch = sorted({r["chunk_line"] for r in rows if r["arm"] == a and int(r["len"]) == n and r["chunk_line"]})
        dd = (mean(v) / cm - 1) * 100 if cm == cm else float("nan")
        word = "n/a" if a in ("default", "default-late") else ("GAIN" if dd >= 2.0 and dd > drift else "LOSS" if dd <= -2.0 else "FLAT")
        L.append(f"  len {n:6d} {a:13s} n={len(v)} mean {mean(v):8.1f}  vs mean(default, default-late) {dd:+6.1f}%  chunk {','.join(ch) or 'none'}  -> {word}")
    if d and dl:
        L.append(f"  len {n:6d} control drift default-late vs default {drift:.1f}%" + ("  ORDER EFFECT (> 5%)" if drift > 5 else ""))
L.append("")
L.append("== proof / AE19 per run")
for r in rows:
    flag = []
    if r["proof"] not in ("ok",):
        flag.append("PROOF " + r["proof"]); bad.append(f"{r['arm']}-{r['len']}-{r['rep']}")
    if r["planner_bad"] == "1":
        flag.append("AE19: 'did not fit' / 'move to the' PRESENT in the log"); bad.append("ae19:" + r["arm"])
    if r["rc"] != "0":
        flag.append("rc " + r["rc"]); bad.append("rc:" + r["arm"])
    if flag:
        L.append(f"  {r['arm']} len {r['len']} rep {r['rep']}: " + "; ".join(flag))
if not [x for x in L if x.startswith("  ") and "PROOF" in x or "AE19" in x]:
    L.append("  all runs: chunk line present and as requested, AE19 strings absent")
L.append("")
try:
    L.append(open(plc).read().rstrip())
except Exception:
    L.append("(no placement lines file)")
L.append("")
if bad:
    L.append("S1 PROOF PROBLEM in %d item(s): %s" % (len(bad), sorted(set(bad))))
L.append("S1 proof=%s" % ("PROBLEM" if bad else "ok"))
open(outp, "w").write("\n".join(L) + "\n")
print("\n".join(L))
