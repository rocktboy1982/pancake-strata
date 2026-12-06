# sourced by every stage
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/coderwt2 || exit 1
export PATH=/opt/rocm/core-10.0/bin:$PATH LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib ROCM_PATH=/opt/rocm/core-10.0 HIP_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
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
screenq() { # screenq NAME SPEC: like screen, prefill floor 0 (load rate only), retries 5
  timeout -k 100 14400 $ABTEST_PYTHON tools/pancake/abtest.py bench/specs/$2.json --tier screen --regime-all --regime-prefill-min 0 --regime-retries 2 --regime-pause 10 --out $D/results/$1.jsonl > $D/results/$1.stdout 2>&1
  rc=$?; echo "SCREEN_DONE rc=$rc prefill-min=0" >> $D/results/$1.stdout; return $rc
}
screent() { # screent NAME SPEC CASES: the screen on a trimmed copy of the spec (cases limited, base-m arms dropped)
  python3 /home/dan/clone-of-d/pancake-box/leads-test/trimspec.py bench/specs/$2.json bench/specs/$2-t.json $3 && screen $1 $2-t
}
screen1() { # screen1 NAME SPEC CASES PLUSARMS: base + the named plus arms only, no warmup / base-late (owner: finish in hours)
  python3 /home/dan/clone-of-d/pancake-box/leads-test/trimspec.py bench/specs/$2.json bench/specs/$2-1.json $3 +$4 && screen $1 $2-1
}
