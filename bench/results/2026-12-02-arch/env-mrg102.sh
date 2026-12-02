# env-mrg102.sh = env-mrg.sh (box copy, PC scratch devbundle/sc/env-mrg.sh) with ROCm core-10.2.  Changed lines: this header, the guard (build-102), the PATH / LD_LIBRARY_PATH / ROCM_PATH line, SPEC_EXE (build-102).  Nothing is added (screenp.sh holds the extra screen function, for either env file).
# Install: $LT/env-mrg102.sh (beside env-mrg.sh, which is NOT touched).  Source it only for jobs that must run on 10.2 as a whole (ctest of build-102, tune_hipblaslt).
# The mixed 10.0 / 10.2 screens (specs 1070, 1070n, 1071) are sourced from env-mrg.sh: their 10.2 arms get STRATA_ROCM_ROOT / ROCM_PATH from the arm env (tools/pancake/abtest.py).
[ -x /home/dan/clone-of-d/pancake-box/leads-test/build-102/strata ] || { echo "ERROR: build-102 not built (build-102/strata missing)"; exit 1; }
# sourced by every stage
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/mrgwt || exit 1
export PATH=/opt/rocm/core-10.2/bin:$PATH LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib ROCM_PATH=/opt/rocm/core-10.2 HIP_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
export ABTEST_PYTHON=/home/dan/clone-of-d/src/Strata-win/.venv/bin/python ABTEST_PREREAD=2 ABTEST_SETTLE_AFTER_LONG_S=20
export TMPDIR=$D/tmp
mkdir -p $D/results
screen() { # screen NAME SPEC   (2026-11-29 05:30: regime prefill limit per spec, retries 3)
  PMIN=$($ABTEST_PYTHON -c "
import json,sys
c=json.load(open('bench/specs/$2.json'))['cases']
l=[x for x in c if x.startswith('long')]
f=l[0] if l else ''
print(2000 if f in ('long64k','longdec64k') else 1900 if f in ('long32k','longdec32k') else 1500 if f=='long10k' else 880 if f=='long3k' else 0)")
  timeout -k 100 14400 $ABTEST_PYTHON tools/pancake/abtest.py bench/specs/$2.json --tier screen --regime-all --regime-prefill-min $PMIN --regime-retries 2 --regime-pause 10 --out $D/results/$1.jsonl > $D/results/$1.stdout 2>&1
  rc=$?; echo "SCREEN_DONE rc=$rc prefill-min=$PMIN" >> $D/results/$1.stdout; return $rc
}
replay() { # replay NAME SPEC [extra args]: a multi-turn replay (tools/pancake/replay_turns.py), one server per arm
  n=$1; sp=$2; shift 2
  timeout -k 100 10800 $ABTEST_PYTHON tools/pancake/replay_turns.py bench/specs/$sp.json --out $D/results/$n "$@" > $D/results/$n.stdout 2>&1
  rc=$?; echo "REPLAY_DONE rc=$rc" >> $D/results/$n.stdout; return $rc
}
screen1() { # screen1 NAME SPEC CASES PLUSARMS: base + the named plus arms only, no warmup / base-late (owner: finish in hours)
  python3 /home/dan/clone-of-d/pancake-box/leads-test/trimspec.py bench/specs/$2.json bench/specs/$2-1.json $3 +$4 && screen $1 $2-1
}
export SPEC_EXE=/home/dan/clone-of-d/pancake-box/leads-test/build-102/strata
