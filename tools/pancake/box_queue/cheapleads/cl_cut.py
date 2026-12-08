#!/usr/bin/env python3
"""cl_cut.py SPEC.json OUT.json ARM1,ARM2,...  : the spec with only the named arms (spec order kept), proof / forbid / compare / predict cut to them (compare entries whose arm or
reference is gone are dropped).  Refuses an unknown arm.  Stdlib only."""
import json, sys
if len(sys.argv) != 4:
    sys.exit(__doc__)
s = json.load(open(sys.argv[1]))
want = sys.argv[3].split(",")
bad = [w for w in want if w not in s["arms"]]
if bad:
    sys.exit("cl_cut: unknown arm(s) %s (have %s)" % (bad, list(s["arms"])))
s["arms"] = {k: v for k, v in s["arms"].items() if k in want}
for key in ("proof", "forbid"):
    if key in s:
        s[key] = {k: v for k, v in s[key].items() if k in want}
if "compare" in s:
    s["compare"] = [c for c in s["compare"] if c["arm"] in want and all(r in want for r in c["ref"])]
if "predict" in s:
    s["predict"] = [p for p in s["predict"] if p["arm"] in want]
with open(sys.argv[2], "w", newline="\n") as f:
    json.dump(s, f, indent=1)
    f.write("\n")
print("cl_cut: %d arms: %s" % (len(s["arms"]), ",".join(s["arms"])))
