#!/usr/bin/env python3
"""cl_mkset.py IN.json OUT.json --budget TOKENS [--max-prompt 3000] [--max-cont 300]
A small token-forcing set for the pass-size probe: from IN (bench/quality/set-v2.json: items id / kind / prompt / cont) one item per kind in turn (shortest first) until
the sum of prompt + cont tokens reaches the budget.  Deterministic.  Items whose prompt or continuation is too long, or whose continuation is missing, are skipped."""
import json, sys

a = sys.argv[1:]
if len(a) < 4 or "--budget" not in a:
    sys.exit(__doc__)
src, dst = a[0], a[1]
opt = lambda f, d: int(a[a.index(f) + 1]) if f in a else d
budget, mp, mc = opt("--budget", 0), opt("--max-prompt", 3000), opt("--max-cont", 300)
st = json.load(open(src))
by = {}
for it in st["items"]:
    if not it.get("cont") or len(it["prompt"]) > mp or len(it["cont"]) > mc:
        continue
    by.setdefault(it["kind"], []).append(it)
for k in by:
    by[k].sort(key=lambda it: (len(it["prompt"]) + len(it["cont"]), it["id"]))
pick, tot, i = [], 0, 0
kinds = sorted(by)
while tot < budget and any(i < len(by[k]) for k in kinds):
    for k in kinds:
        if i < len(by[k]) and tot < budget:
            it = by[k][i]
            pick.append(it)
            tot += len(it["prompt"]) + len(it["cont"])
    i += 1
if not pick:
    sys.exit("cl_mkset: no item fits")
out = {"about": "cl_mkset: %d items of %s, %d tokens (prompt + cont), %d scored (cont)" % (len(pick), src, tot, sum(len(x["cont"]) for x in pick)), "items": pick}
with open(dst, "w", newline="\n") as f:
    json.dump(out, f, separators=(",", ":"))
print(out["about"])
