#!/usr/bin/env python3
"""wbg_spec.py SRC.json OUT.json ARMS LOGDIR TAG EXE : cut a WBUDGET gate spec to the wanted arms (comma list, 'ref' is always first = the stock that is scored twice),
point every arm's engine log at LOGDIR/engine-TAG-ARM.log, and REFUSE unless every kept arm runs the one binary EXE (the same-binary rule: ref, ecap and wb arms all run build-q20).
Stdlib only; reads one file, writes one file; exit 2 on any problem."""
import json, sys
src, out, names, logdir, tag, exe = sys.argv[1:7]
s = json.load(open(src))
want = ["ref"] + [n for n in names.split(",") if n and n != "ref"]
bad = [n for n in want if n not in s["arms"]]
if bad:
    sys.exit("wbg_spec: unknown arm(s) %s (spec has %s)" % (bad, list(s["arms"])))
if len(set(want)) != len(want):
    sys.exit("wbg_spec: duplicate arm in %s" % want)
if len(want) < 2:
    sys.exit("wbg_spec: no candidate arm named in WBG_ARMS=%s" % names)
arms = {}
for n in want:
    a = s["arms"][n]
    if a.get("exe") != exe:
        sys.exit("wbg_spec: arm %s exe %r != %r (same-binary rule)" % (n, a.get("exe"), exe))
    a.setdefault("config", {})["log"] = "%s/engine-%s-%s.log" % (logdir, tag, n)
    a.setdefault("env", {}).pop("STRATA_DECODE_TIMING", None)
    arms[n] = a
s["arms"] = arms
json.dump(s, open(out, "w"), indent=1)
print("wbg_spec: wrote %s arms %s exe %s" % (out, want, exe))
