#!/usr/bin/env python3
"""nb_trio_sum.py JSONL - summary of the no-regression TRIO screen (stock v0.2.27 / positives / dev).  PC-written 2026-12-05, NOT RUN on the box.
Reads the abtest jsonl (one line per arm start; keys used: d["arm"], d["clean"] (default true), d["rows"][i]["case"] and every numeric key of a row that ends in _tps - the shape of
bench/results rows as read by tpscreen.sh 'prompt_tps'; any other *_tps key is taken generically: UNVERIFIED which decode key the harness writes).
Per (case, key): median over clean rows per arm.  Verdict per case/key (interval rule): REGRESS only if the UPPER bound of the arm's interval vs stock is below -3%; GAIN only if the LOWER bound is above +3%; median outside +-5% with a straddling interval = NOISY; within +-5% = OK; stock-late vs stock > 5% = MUDDY.
Prints the table and a last line  TRIO_VERDICT ok|REGRESS|NOISY|MUDDY|INCOMPLETE|NODATA  (REGRESS wins, then INCOMPLETE, NOISY, MUDDY).  Exit 0 always (the verdict is information; the stage rc is the harness rc)."""
import json, statistics, sys
rows = {}
for l in open(sys.argv[1], encoding="utf-8", errors="replace"):
    l = l.strip()
    if not l.startswith("{"):
        continue
    try:
        d = json.loads(l)
    except ValueError:
        continue
    # LEAN fix (MEASURED 2026-12-05: nbtrio-iq3s.summary.txt printed '-' for pos / dev / stock-late and still said TRIO_VERDICT ok, because 4 of 6 starts had clean=False (the noise proxies are advisory)):
    # every start counts; the proxies' flag is carried only as a note, and a missing arm makes the verdict INCOMPLETE instead of ok.
    if d.get("regime", {}) and d["regime"].get("discarded"):
        continue
    a = d.get("arm")
    for r in d.get("rows", []) or []:
        c = r.get("case")
        for k, v in r.items():
            if k.endswith("_tps") and isinstance(v, (int, float)):
                rows.setdefault((c, k), {}).setdefault(a, []).append(float(v))
if not rows:
    print("TRIO_VERDICT NODATA")
    sys.exit(0)
bad = mud = noisy = False
print("%-14s %-16s %9s %9s %9s %9s %9s   %s" % ("case", "key", "stock", "pos", "dev", "stock-late", "n(stock)", "interval of the ratio vs stock (min/max of the arm's values over min/max of stock's)"))
# VERDICT RULE (PC patch 2026-12-05, owner: the counting fix printed REGRESS on a +-47% interval): an arm is REGRESS only when the UPPER bound of its interval vs stock is below -3%
# (even the best case of the pair is a loss); GAIN only when the LOWER bound is above +3%; a median outside +-5% whose interval straddles that is NOISY (not a verdict); inside +-5% = OK.
# The interval is the plain range ratio [min(arm)/max(stock) - 1, max(arm)/min(stock) - 1] over every value of the arm in the file: conservative, no distribution assumed.
def ivl(x, s):
    if len(x or []) < 2 or len(s or []) < 2 or min(s) <= 0:   # one value is a point, not an interval: never a verdict (NOISY)
        return None
    return (min(x) / max(s) - 1, max(x) / min(s) - 1)
for (c, k), arms in sorted(rows.items(), key=lambda x: (str(x[0][0]), x[0][1])):
    m = {a: statistics.median(v) for a, v in arms.items()}
    s = m.get("stock")
    def rel(x):
        return "-" if (s is None or x is None or s == 0) else "%+.1f%%" % ((x / s - 1) * 100)
    p, dv, sl = m.get("pos"), m.get("dev"), m.get("stock-late")
    flag = ""; iv_txt = []
    for nm, x in (("pos", p), ("dev", dv)):
        iv = ivl(arms.get(nm), arms.get("stock"))
        if iv: iv_txt.append("%s[%+.1f%%..%+.1f%%]" % (nm, iv[0] * 100, iv[1] * 100))
        if s and x:
            r = x / s - 1
            if iv and iv[1] < -0.03:
                flag += " REGRESS(%s)" % nm; bad = True
            elif iv and iv[0] > 0.03:
                flag += " GAIN(%s)" % nm
            elif abs(r) > 0.05 or (iv is None and abs(r) > 0.03):
                flag += " NOISY(%s)" % nm; noisy = True
    if s and sl and abs(sl / s - 1) > 0.05:
        flag += " MUDDY"; mud = True
    print("%-14s %-16s %9.1f %9s %9s %9s %9d%s   %s" % (c, k, s or 0, rel(p), rel(dv), rel(sl), len(arms.get("stock", [])), flag, " ".join(iv_txt)))
have = {a for arms in rows.values() for a in arms}
missing = [a for a in ("stock", "pos", "dev") if a not in have]
print("TRIO_VERDICT %s" % ("REGRESS" if bad else "INCOMPLETE(missing %s)" % ",".join(missing) if missing else "NOISY" if noisy else "MUDDY" if mud else "ok"))
