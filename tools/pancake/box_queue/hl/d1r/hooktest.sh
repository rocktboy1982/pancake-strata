#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
T=$(mktemp -d /tmp/hk.XXXXXX); trap 'rm -rf "$T"' EXIT
mkdir -p $T/results/pf27cmpo.d
printf 'RD_HEADER x\nruntime=/opt/rocm/core-10.2  hipblaslt_lib=x\n' > $T/results/pf27cmpo.rd-binary.txt
RD_LABEL=pf27cmpo BS_STATE_DIR=$T/state python3 - $T <<'PYEOF'
import json, sys
sys.path.insert(0, "/home/dan/clone-of-d/pancake-box/leads-test/pf27")
import pf_cmp
T = sys.argv[1]
D = "/home/dan/clone-of-d/pancake-box/leads-test"
spec = json.load(open(D + "/pf27/specs/1916-pf27-cmp-ornith.json"))
sys.path.insert(0, D + "/hl/ft")
rec = {"recs": [{"id": "long16k", "pps": 81.9}, {"id": "p1", "pps": 5}]}
fp = {"exe": "e", "preset": "pp", "set": "0123456789abcdef", "env": ["A=1"], "kind": "cmp"}
pf_cmp.store_baseline(T + "/results/pf27cmpo.d", D + "/hl/ft", T + "/results/refcache", spec, rec, "KEY1", fp)
import subprocess
print(subprocess.run(["python3", D + "/hl/ft/bs_store.py", "list", "--root", T + "/results/baselines"], capture_output=True, text=True).stdout)
PYEOF
