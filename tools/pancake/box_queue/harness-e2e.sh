#!/bin/sh
# harness-e2e.sh: the shared-start end-to-end test of port/v0223-harness (a pytest file whose name carries a gate word, so it runs from this wrapper)
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/wt && git fetch -q ../har.bundle origin/port/v0223-harness:refs/heads/port/v0223-harness1 || exit 1
[ -d $D/harwt ] || git worktree add -q ../harwt port/v0223-harness1 || exit 1
git -C $D/harwt log --oneline -1 > $D/results/harness-head.txt
cd $D/harwt || exit 1
PY=/home/dan/clone-of-d/src/Strata-win/.venv/bin/python; [ -x "$PY" ] || PY=python3
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$D/tmp
$PY -m pytest tools/pancake/test_abtest_e2e.py -k shared_start -q -p no:cacheprovider > $D/results/harness-e2e.txt 2>&1
echo "rc=$?" >> $D/results/harness-e2e.txt
tail -15 $D/results/harness-e2e.txt
