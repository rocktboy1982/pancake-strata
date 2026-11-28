#!/bin/sh
# ab.sh NAME SPEC [abtest flags]: one confirm-tier A/B of the port, results in /home/dan/auto-runs/port0223
cd /home/dan/clone-of-d/src/port-v0223/wt/integ || exit 1
export PATH=/opt/rocm/core-10.0/bin:$PATH LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib HIP_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
export ABTEST_PYTHON=/home/dan/clone-of-d/src/Strata-win/.venv/bin/python ABTEST_PREREAD=2 ABTEST_SETTLE_AFTER_LONG_S=120
O=/home/dan/auto-runs/port0223; n=$1; sp=$2; shift 2
$ABTEST_PYTHON tools/pancake/abtest.py $sp --tier confirm --block 3 --warmup 1 --outlier robust --reclaim-max 3 --reps 5 --no-early-stop "$@" --out $O/$n.jsonl > $O/$n.stdout 2>&1
echo "AB_DONE rc=$?" >> $O/$n.stdout
