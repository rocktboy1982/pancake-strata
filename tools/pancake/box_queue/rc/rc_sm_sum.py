#!/usr/bin/env python3
"""rc_sm_sum.py JSONL - verdict of the small no-regression test rcsm-*.  PC-written 2026-12-07, NOT RUN on the box.  Reads the harness jsonl (arm, rep, rows[case].decode_tps, texts{case:sha1[:16]}, regime{slow,load}).
FAST start = regime.slow false (pack load >= 0.8 GiB/s); slow starts are listed and never averaged.
Speed rule: rc = mean of the fast rc starts, base = mean of the fast pos starts; ratio < 0.97 (-3%) on short or edit = REGRESS.
MUDDY: fewer than 2 fast starts on either side, or the fast pos starts of a case differ by more than 5% (max/min), or the same for the rc starts of a case (box drift): no speed verdict.
EXACTNESS (pos vs rc is bitwise exact by design: L11): the greedy text hash of each case.  The harness text is placement-dependent between engine starts even for ONE binary (rcnr-iq2xs: same pos binary gave
4 different 'short' hashes in 4 starts), so: if all pos hashes of the case agree, every rc hash must equal it (else TEXT-REGRESS = a bug); if the pos starts differ among themselves, an rc hash that is one of the pos
hashes is 'ok (placement-dependent)', an rc hash outside the pos set is UNDECIDED (information only: not a verdict).
Last line  RC_VERDICT ok|REGRESS|MUDDY|NODATA.  Exit 0 always."""
import json, sys
recs = []
for l in open(sys.argv[1], encoding="utf-8", errors="replace"):
    l = l.strip()
    if l.startswith("{"):
        try: recs.append(json.loads(l))
        except ValueError: pass
if not recs:
    print("RC_VERDICT NODATA"); sys.exit(0)
CASES = ["short", "edit"]
def fast(r):
    g = r.get("regime")
    return bool(g) and not g.get("slow")
print("starts (arm rep attempt: load GiB/s, fast?, decode short/edit, text hashes):")
for r in recs:
    g = r.get("regime") or {}
    dec = {x["case"]: x.get("decode_tps") for x in r.get("rows", [])}
    print("  %-4s rep %s att %s load %s %s  short %s edit %s  texts %s%s" % (r["arm"], r.get("rep"), r.get("attempt"), g.get("load"), "FAST" if fast(r) else "SLOW(excluded)",
          dec.get("short"), dec.get("edit"), json.dumps(r.get("texts", {}), sort_keys=True), "" if r.get("clean", True) else " noisy"))
by = {a: [r for r in recs if r["arm"] == a and fast(r)] for a in ("pos", "rc")}
muddy = len(by["pos"]) < 2 or len(by["rc"]) < 2
if muddy: print("MUDDY: fast starts pos=%d rc=%d (need >= 2 each)" % (len(by["pos"]), len(by["rc"])))
bad = False
print("%-6s %9s %9s %8s %s" % ("case", "pos mean", "rc mean", "rc/pos", "spread pos / rc"))
for c in CASES:
    v = {a: [x["decode_tps"] for r in by[a] for x in r.get("rows", []) if x["case"] == c and x.get("decode_tps")] for a in by}
    if not v["pos"] or not v["rc"]:
        print("%-6s no fast data" % c); muddy = True; continue
    pm, rm = sum(v["pos"]) / len(v["pos"]), sum(v["rc"]) / len(v["rc"])
    sp = {a: (max(x) / min(x) - 1) * 100 if len(x) > 1 else 0.0 for a, x in v.items()}
    fl = ""
    if sp["pos"] > 5 or sp["rc"] > 5: fl += " MUDDY(spread>5%)"; muddy = True
    if rm / pm < 0.97: fl += " BELOW-3%"; bad = True
    print("%-6s %9.1f %9.1f %+7.1f%% %.1f%% / %.1f%%%s" % (c, pm, rm, (rm / pm - 1) * 100, sp["pos"], sp["rc"], fl))
tbad = False
for c in CASES:
    ph = [r["texts"][c] for r in recs if r["arm"] == "pos" and c in r.get("texts", {})]
    rh = [r["texts"][c] for r in recs if r["arm"] == "rc" and c in r.get("texts", {})]
    if not ph or not rh: print("text %-5s no data" % c); continue
    if len(set(ph)) == 1:
        ok = all(h == ph[0] for h in rh); print("text %-5s pos hashes agree (%s): rc %s" % (c, ph[0], "IDENTICAL" if ok else "DIFFERS -> TEXT-REGRESS")); tbad |= not ok
    else:
        inn = [h in set(ph) for h in rh]
        print("text %-5s pos hashes differ among themselves (placement-dependent): rc hashes in the pos set %d of %d%s" % (c, sum(inn), len(rh), "" if all(inn) else "  UNDECIDED (information)"))
print("RC_VERDICT %s" % ("REGRESS" if tbad else "MUDDY" if muddy else "REGRESS" if bad else "ok"))
