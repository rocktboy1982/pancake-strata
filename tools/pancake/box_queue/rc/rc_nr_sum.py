#!/usr/bin/env python3
"""rc_nr_sum.py JSONL [nr|cmp] - verdict of the rc verification runs.  PC-written 2026-12-06, NOT RUN on the box.  Reads the abtest jsonl exactly as nb_trio_sum.py does
(d["arm"], d["clean"], d["rows"][i]["case"], every numeric *_tps key); median over clean starts per (case, key).
nr : base = mean of pos and rc-pos-late (the same binary twice).  rc within -5% of base = OK; below -5% = REGRESS; rc-pos-late vs pos beyond 5% = MUDDY (drift).  Gains are reported, not a goal.
cmp: arms old / stock / rc: prints rc vs old and rc vs stock per case/key; no verdict (information for the README table; fast-regime rows only).
Last line  RC_VERDICT ok|REGRESS|MUDDY|NODATA  (nr) or  RC_CMP done  (cmp).  Exit 0 always."""
import json, statistics, sys
mode = sys.argv[2] if len(sys.argv) > 2 else "nr"
rows = {}
for l in open(sys.argv[1], encoding="utf-8", errors="replace"):
    l = l.strip()
    if not l.startswith("{"): continue
    try: d = json.loads(l)
    except ValueError: continue
    if not d.get("clean", True): continue
    a = d.get("arm")
    for r in d.get("rows", []) or []:
        for k, v in r.items():
            if k.endswith("_tps") and isinstance(v, (int, float)):
                rows.setdefault((r.get("case"), k), {}).setdefault(a, []).append(float(v))
if not rows:
    print("RC_VERDICT NODATA" if mode == "nr" else "RC_CMP NODATA"); sys.exit(0)
rel = lambda x, b: "-" if not (x and b) else "%+.1f%%" % ((x / b - 1) * 100)
if mode == "nr":
    bad = mud = False
    print("%-12s %-16s %9s %9s %9s %9s %5s" % ("case", "key", "pos", "rc", "pos-late", "rc/base", "n"))
    for (c, k), arms in sorted(rows.items(), key=lambda x: (str(x[0][0]), x[0][1])):
        m = {a: statistics.median(v) for a, v in arms.items()}
        pos, rc, late = m.get("pos"), m.get("rc"), m.get("rc-pos-late")
        base = statistics.mean([x for x in (pos, late) if x]) if (pos or late) else None
        flag = ""
        if base and rc and rc / base < 0.95: flag += " REGRESS"; bad = True
        if pos and late and abs(late / pos - 1) > 0.05: flag += " MUDDY(drift %s)" % rel(late, pos); mud = True
        print("%-12s %-16s %9.1f %9.1f %9.1f %9s %5d%s" % (c, k, pos or 0, rc or 0, late or 0, rel(rc, base), len(arms.get("rc", [])), flag))
    print("RC_VERDICT %s" % ("REGRESS" if bad else "MUDDY" if mud else "ok"))
else:
    print("%-12s %-16s %9s %9s %9s %10s %10s" % ("case", "key", "old", "stock", "rc", "rc/old", "rc/stock"))
    for (c, k), arms in sorted(rows.items(), key=lambda x: (str(x[0][0]), x[0][1])):
        m = {a: statistics.median(v) for a, v in arms.items()}
        print("%-12s %-16s %9.1f %9.1f %9.1f %10s %10s" % (c, k, m.get("old") or 0, m.get("stock") or 0, m.get("rc") or 0, rel(m.get("rc"), m.get("old")), rel(m.get("rc"), m.get("stock"))))
    print("RC_CMP done")
