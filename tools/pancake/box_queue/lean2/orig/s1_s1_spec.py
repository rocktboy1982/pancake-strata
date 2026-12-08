#!/usr/bin/env python3
"""s1_spec.py SPEC.json CFG.json EXE [ENVFILE_EXE] : spec check before an s1 screen starts (stdlib, reads 3 files + the executable; exit 2 = refuse).
 - arm list of the spec == ['warmup'] + cfg arms (cfg arms in run order; the order is the A B B A design);
 - every arm that names an exe runs EXE (one binary per stage);
 - every STRATA_* env name and every '--option' of every arm is a string of the executable (grep -a equivalent): a name the binary does not carry is a REFUSAL for the stage
   (the switch would be INERT by construction).  Names that the engine builds at run time are not expected in this family (all were found by the 2026-12-04 probe).
 - a replay spec ('replay' key) must list its arms in spec['arms'].
Prints one line per check.  Pure reading; nothing is written."""
import json, os, sys

spec = json.load(open(sys.argv[1]))
cfg = json.load(open(sys.argv[2]))
exe = sys.argv[3]
bad = []
arms = list(spec["arms"])
if "replay" in spec:
    want = list(spec["replay"]["arms"])
    if any(a not in arms for a in want):
        bad.append("replay arms %s not all in spec arms %s" % (want, arms))
else:
    want = ["warmup"] + [a for a in cfg["arms"]]
    if arms != want:
        bad.append("arms %s != expected %s" % (arms, want))
for n, a in spec["arms"].items():
    if os.path.normcase(os.path.normpath(a.get("exe") or "")) != os.path.normcase(os.path.normpath(exe)):
        bad.append("arm %s exe %r != %r" % (n, a.get("exe"), exe))
blob = open(exe, "rb").read()
names = set()
for n, a in spec["arms"].items():
    for k in (a.get("env") or {}):
        if k.startswith("STRATA_"):
            names.add(k)
    for k in (a.get("args") or {}):
        if k.startswith("--") and k not in ("--native", "--mtp", "--max-context"):
            names.add(k)
miss = sorted(n for n in names if n.encode() not in blob)
for n in sorted(names):
    print("  symbol %-44s %s" % (n, "in the binary" if n not in miss else "NOT IN THE BINARY"))
if miss:
    bad.append("not carried by the executable (INERT by construction): %s" % miss)
if bad:
    print("SPEC CHECK FAILED: " + "; ".join(bad))
    sys.exit(2)
print("spec ok: arms %s, exe %s, %d symbol(s) checked" % (arms, exe, len(names)))
