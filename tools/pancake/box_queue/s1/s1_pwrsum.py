#!/usr/bin/env python3
"""s1_pwrsum.py RESULTS_DIR OUTFILE LEVEL0 PROFILE0 : ABBA summary of the power-profile screen (read-only, stdlib).  Reads results/s1pwr{A1,B1,B2,A2}.jsonl (kept, non-discarded starts).
Per case: A = mean of the A runs, B = mean of the B runs, B vs A in percent, the A1-vs-A2 and B1-vs-B2 spreads (the drift of the design: > 5% = ORDER EFFECT), plus the cold prompt tok/s of the long
case rows when present (a prefill loss is a kill).  Verdict words PROPOSED: POSITIVE B >= +1.0% decode on >= 2 cases and no prefill loss > 1%, NEGATIVE <= -1.0%, else FLAT (R11 kill rule: below +1%)."""
import json, os, sys
d, outp, lv0, ai0 = sys.argv[1:5]
R = {}
for x in ("A1", "B1", "B2", "A2"):
    p = "%s/s1pwr%s.jsonl" % (d, x)
    recs = [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []
    k = {}
    for r in recs:
        if r.get("arm") == "warmup" or (r.get("regime") or {}).get("discarded"):
            continue
        k[r["rep"]] = r
    dec, pre = {}, {}
    for r in k.values():
        for row in r.get("rows", []):
            if row.get("decode_tps") is not None:
                dec.setdefault(row["case"], []).append(row["decode_tps"])
            if row.get("prompt_tps") is not None:
                pre.setdefault(row["case"], []).append(row["prompt_tps"])
    R[x] = (dec, pre)
mean = lambda v: sum(v) / len(v) if v else float("nan")
L = ["== ABBA of the GPU power profile (A = level %s profile index %s as found; B = manual + COMPUTE)" % (lv0, ai0)]
pos = 0
cases = sorted({c for x in R for c in R[x][0]})
ploss = False
for c in cases:
    a = [v for x in ("A1", "A2") for v in R[x][0].get(c, [])]
    b = [v for x in ("B1", "B2") for v in R[x][0].get(c, [])]
    if not a or not b:
        L.append("  %-12s missing A or B values" % c); continue
    dl = (mean(b) / mean(a) - 1) * 100
    sa = abs(mean(R["A2"][0].get(c, [float("nan")])) / mean(R["A1"][0].get(c, [float("nan")])) - 1) * 100
    sb = abs(mean(R["B2"][0].get(c, [float("nan")])) / mean(R["B1"][0].get(c, [float("nan")])) - 1) * 100
    L.append("  %-12s A %.1f (A1 %.1f, A2 %.1f) B %.1f (B1 %.1f, B2 %.1f)  B vs A %+.1f%%  spreads A1/A2 %.1f%% B1/B2 %.1f%%%s" % (
        c, mean(a), mean(R["A1"][0].get(c, [])), mean(R["A2"][0].get(c, [])), mean(b), mean(R["B1"][0].get(c, [])), mean(R["B2"][0].get(c, [])), dl, sa, sb, "  ORDER EFFECT" if max(sa, sb) > 5 else ""))
    pos += dl >= 1.0
    pa = [v for x in ("A1", "A2") for v in R[x][1].get(c, [])]
    pb = [v for x in ("B1", "B2") for v in R[x][1].get(c, [])]
    if pa and pb:
        dp = (mean(pb) / mean(pa) - 1) * 100
        L.append("  %-12s cold prompt tok/s A %.0f B %.0f (%+.1f%%)" % (c, mean(pa), mean(pb), dp))
        ploss |= dp < -1.0
neg = sum(1 for c in cases if (lambda a, b: a and b and (mean(b) / mean(a) - 1) * 100 <= -1.0)([v for x in ("A1", "A2") for v in R[x][0].get(c, [])], [v for x in ("B1", "B2") for v in R[x][0].get(c, [])]))
word = "POSITIVE" if pos >= 2 and not ploss else "NEGATIVE" if neg >= 2 or ploss else "FLAT"
L.append("VERDICT (proposed): %s%s" % (word, "  (prefill loss)" if ploss else ""))
L.append("clock summaries: " + ", ".join(sorted(f for f in os.listdir(d) if f.startswith("s1pwr") and f.endswith("clock-summary.txt"))))
open(outp, "w").write("\n".join(L) + "\n")
print("\n".join(L))
