#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
python3 - <<'PY'
import json,glob
for f in sorted(glob.glob("results/gp-q20-qg/*.json"))[:6]+glob.glob("results/gp-q20-tg/*.json")[:0]:
    try: j=json.load(open(f))
    except Exception as e: continue
    if isinstance(j,dict): print(f, "lib_dirs=", j.get("lib_dirs"), "env_keys=", list((j.get("env") or {}).keys())[:6], "exe=", j.get("exe"))
PY
grep -n -o -E '"lib_dirs"[^]]*]' results/gp-q20-qg/spec.json rd/gp-q20-qg/wbg/*.json 2>/dev/null | head -4 | cut -c1-200
grep -rn -o -E 'lib_dirs[^]]*\]' wbg/*.py | head -4 | cut -c1-200
