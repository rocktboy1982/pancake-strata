#!/bin/sh
# dprobe.sh: the install-time drafter probe (tools/pancake/drafter_probe.py of port/v0223-drafter-probe) run for real on the dev build, WITHOUT --apply
D=/home/dan/clone-of-d/pancake-box/leads-test
[ -x $D/build-dev/strata ] || { echo "ERROR: dev not built"; exit 1; }
cd $D/wt && git fetch -q ../dp.bundle origin/port/v0223-drafter-probe:refs/heads/port/v0223-drafter-probe1 || exit 1
[ -d $D/dpwt ] || git worktree add -q ../dpwt port/v0223-drafter-probe1 || exit 1
git -C $D/dpwt log --oneline -1 > $D/results/dprobe-head.txt; cat $D/results/dprobe-head.txt
mkdir -p $D/results/dprobe
python3 - <<'PY'
import json
d = '/home/dan/clone-of-d/pancake-box/leads-test'
c = json.load(open(d + '/results/s520/base.json'))
c['exe'] = d + '/build-dev/strata'
json.dump(c, open(d + '/results/dprobe/run-config.json', 'w'), indent=1)
print('run config exe', c['exe'])
PY
cd $D/dpwt || exit 1
export PATH=/opt/rocm/core-10.0/bin:$PATH LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib ROCM_PATH=/opt/rocm/core-10.0 HIP_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$D/tmp ABTEST_PREREAD=2 ABTEST_SETTLE_AFTER_LONG_S=20
PY=/home/dan/clone-of-d/src/Strata-win/.venv/bin/python; [ -x "$PY" ] || PY=python3
cp $D/results/dprobe/run-config.json $D/results/dprobe/run-config.orig.json
timeout -k 100 1500 $PY tools/pancake/drafter_probe.py --config $D/results/dprobe/run-config.json --workload mixed --max-minutes 15 > $D/results/dprobe.stdout 2>&1
rc=$?
echo "drafter_probe rc=$rc"
cmp -s $D/results/dprobe/run-config.json $D/results/dprobe/run-config.orig.json && echo "config unchanged (no --apply)" || echo "WARNING: the run config changed"
tail -40 $D/results/dprobe.stdout
exit 0
