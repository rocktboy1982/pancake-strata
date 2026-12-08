#!/bin/sh
# wbgprobe.sh - READ-ONLY plan check of the WBUDGET gate specs against the REAL box tools (positives tree p24wt): the gate scripts' own first step.  Starts NO engine and NO server, no GPU.
# Writes only under $P (a new directory).  Run: sh wbgprobe.sh      Needs in $P: wbg_spec.py, wbg-q20-spec.json, wbg-iq3s-spec.json (scp'd copies; nothing is installed under $D/wbg).
D=/home/dan/clone-of-d/pancake-box/leads-test
P=$D/hl/wbgprobe
. $D/env-p24.sh || exit 1          # cd $D/p24wt, ABTEST_PYTHON
EXE=$D/build-q20/strata
echo "exe: $(ls -l $EXE 2>&1)"; sha1sum $EXE | cut -c1-12
for tag in q20 iq3s; do
  sp=$P/wbg-$tag-spec.json
  $ABTEST_PYTHON $P/wbg_spec.py $sp $P/run-$tag.json ref,ecap,ecap1,wb30,wb15 $D/results/wbg-gates $tag $EXE || { echo "FAIL spec cut $tag"; continue; }
  echo "== quality gate dry run ($tag, --fill, set-v2 prompts)"
  $ABTEST_PYTHON - bench/quality/set-v2.json $P/set-$tag-pending.json <<'PYEOF'
import json, sys
st = json.load(open(sys.argv[1]))
for it in st["items"]:
    it["cont"] = None
json.dump(st, open(sys.argv[2], "w"), separators=(",", ":"))
PYEOF
  $ABTEST_PYTHON tools/pancake/quality_gate.py $P/run-$tag.json --out $P/qgout-$tag --set $P/set-$tag-pending.json --fill --dry-run 2>&1 | tail -8
  echo "rc=$?"
  echo "== task gate dry run ($tag, default set)"
  $ABTEST_PYTHON tools/pancake/task_gate.py $P/run-$tag.json --tasks bench/tasks/default.json --reps 5 --no-base-repeat --dry-run 2>&1 | tail -8
  echo "== task gate dry run ($tag, history set)"
  $ABTEST_PYTHON tools/pancake/task_gate.py $P/run-$tag.json --tasks $D/gates-iq3s/repo-history.json --reps 3 --limit 100 --tasks-only --no-base-repeat --dry-run 2>&1 | tail -6
done
echo "WBGPROBE_DONE (files in $P)"
