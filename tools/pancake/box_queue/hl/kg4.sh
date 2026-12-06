#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
# orphans of the interrupted gp-kvg-orn: exact pids, children first
kill -TERM 3144841 2>/dev/null && echo "term engine 3144841"
sleep 3
kill -TERM 3144323 2>/dev/null && echo "term gate 3144323"
kill -TERM 3144320 2>/dev/null && echo "term timeout 3144320"
sleep 12
ps -eo pid,args | grep -E 'q36kv_gate|build-pos27-102/[s]trata' | grep -v grep | cut -c1-120
# partials aside (kept), marker so the old line is not re-run, lean copy of the script + stage
for f in results/kvw-g-orn results/kvw-g-orn.*; do [ -e "$f" ] || continue; case "$f" in *.partial-*) continue;; esac; mv "$f" "$f.partial-2330" && echo "moved $f"; done
touch state/gp-kvg-orn.failed
sed -e 's/--agree-lens 10000,32768,65536/--agree-lens 10000,32768/' -e 's/--needle-lens 32768,65536/--needle-lens 32768/' -e 's/--needle-seeds 2:1/--needle-seeds 1:1/' q36kv/kv_gate.sh > q36kv/kv_gate_lean.sh
grep -n -E 'agree-lens|needle-lens|needle-seeds' q36kv/kv_gate_lean.sh | cut -c1-200
sh -n q36kv/kv_gate_lean.sh && echo shok
python3 - <<'PY'
import os, shutil, sys
D = "/home/dan/clone-of-d/pancake-box/leads-test"; ST = D + "/stages.txt"; BK = ST + ".bak-kvgl"
if os.path.exists(BK): sys.exit("backup exists")
L = open(ST, encoding="utf-8").read().split("\n")[:-1]
names = [l.split("|")[0] for l in L]
old = [l for l in L if l.split("|")[0] == "gp-kvg-orn"][0]
a, q, c = old.split("|", 2)
c = c.replace("RD_STAGE=gp-kvg-orn ", "RD_STAGE=gp-kvg-orn-l ").replace("RD_LABEL=kvw-g-orn ", "RD_LABEL=kvw-g-orn-l ").replace("kv_gate.sh kvw-g-orn orn", "kv_gate_lean.sh kvw-g-orn-l orn")
assert "kv_gate_lean.sh kvw-g-orn-l orn" in c and "RD_STAGE=gp-kvg-orn-l" in c, c
new = "gp-kvg-orn-l|%s|%s" % (q, c)
shutil.copyfile(ST, BK)
i = names.index("gp-kvg-orn")
L = L[:i + 1] + [new] + L[i + 1:]
open(ST + ".tmp", "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n"); os.replace(ST + ".tmp", ST)
print("inserted gp-kvg-orn-l"); print(new[:300])
PY
rm -f LEADS_PAUSE; sleep 20
grep -E 'START|END|FAIL|hb' run.log | tail -2 | cut -c1-140
