#!/usr/bin/env python3
"""tfa_gatespec.py SPEC.json OUT.json ARM[,ARM...] : a gate spec (arms ref + the named lossy arms, cases short+edit) cut from a tfa spec (1451/1452). Stdlib only; reads one file, writes one file."""
import json, sys
src, out, names = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
s = json.load(open(src))
arms = {"ref": s["arms"]["ref"]}
for n in names:
    if n != "ref":
        arms[n] = s["arms"][n]
for a in arms.values():
    a["env"].pop("STRATA_DECODE_TIMING", None)      # a diagnostic, not part of the gated arm
g = {"base": s["base"], "note": "gate spec cut from %s: arms %s (transfer program tfa, NOT RUN)" % (src.split("/")[-1], ",".join(arms)),
     "lossy": True, "cases": ["short", "edit"], "reps": 1, "arms": arms}
json.dump(g, open(out, "w"), indent=1)
print("wrote", out, "arms", list(arms))
