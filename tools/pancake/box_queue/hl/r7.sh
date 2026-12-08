#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
python3 - <<'PY'
import json
j=json.load(open("results/gp-q20-qg2/ecap.json"))
e=j.get("env") or {}
print({k:v for k,v in e.items() if "TUNING" in k or "HIPBLASLT" in k})
PY
ls build-pos27-102/tuning/ | head -4
grep -rn -o -E 'STRATA_HIPBLASLT_TUNING[^,]{0,120}' wbg/wbg-q20-spec.json | head -3
