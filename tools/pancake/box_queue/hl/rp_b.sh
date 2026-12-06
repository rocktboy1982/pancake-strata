#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/results
echo "== logs with a tier line (any)"; grep -rl -a 'strata-q36: tier' --include=*.log . 2>/dev/null | head -8
echo "== a tier line sample"; grep -rh -a 'strata-q36: tier' --include=*.log . 2>/dev/null | head -2 | cut -c1-300
echo "== s1 spec proofs"; python3 - <<'PY'
import json
for f in ("../s1/specs/1600-s1-q36-flags.json","../s1/specs/1601-s1-q36-resident.json"):
    s=json.load(open(f)); print(f)
    for a,v in s.get("proof",{}).items(): print(" ",a,v)
    for a,v in s["arms"].items(): print(" arm",a,v.get("env"),v.get("args"))
PY
echo "== s1 engine logs of the last q36 s1 run (any)"; ls -d s1q36* rd-old/s1q36* 2>/dev/null | head
