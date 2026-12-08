#!/bin/sh
# defcheck.sh: spec 703 (deferral finite check, short case, arms base / check / check-below1) and the NON-FINITE grep over its engine logs
D=/home/dan/clone-of-d/pancake-box/leads-test
. $D/env-def.sh || exit 1
screen1 defcheck 703-v0223-defer-finite-check short check
for f in $D/results/defcheck/*.engine.log; do echo "== $f"; grep -E "NON-FINITE|DEFER_CHECK|deferred|capturing the" "$f" | head -20; done > $D/results/defcheck-lines.txt 2>&1
grep -h "NON-FINITE" $D/results/defcheck/*.engine.log | head -10 > $D/results/defcheck-nonfinite.txt 2>&1
echo DEFCHECK_DONE
