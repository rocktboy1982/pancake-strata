# nb_env.sh generated 2026-12-06 14:38:37 for build-rc27-102 from env-pos27-102.sh (text substitution only; rc_make.sh)
# nb_env.sh generated 2026-12-05 03:49:19 for build-rc27-102 from env-hl102d.sh (text substitution only; nb102 variant)
[ -x /home/dan/clone-of-d/pancake-box/leads-test/build-rc27-102/strata ] || { echo "ERROR: build-rc27-102/strata missing"; exit 1; }
# env-hl102.sh: 10.2 libs + build-rc27-102 (made by hl_fix102.sh)
# Made by text substitution: build-mrg->build-p24, mrgwt->p24wt (= env-p24.sh), then core-10.0->core-10.2 and build-p24->build-rc27-102.  On the box it can be regenerated from env-p24.sh with:
#   sed -e 's#core-10[.]0#core-10.2#g' -e 's#build-p24#build-rc27-102#g' $D/env-p24.sh > $D/env-p24-102.sh   (env-p24.sh has no other 10.0 / build-p24 text)
# Install: $D/env-p24-102.sh (beside env-p24.sh, which is NOT touched).  Source it only for jobs that must run on 10.2 as a whole (ctest of build-rc27-102, tune_hipblaslt).
# The mixed 10.0 / 10.2 screens (specs 1110, 1111) are sourced from env-p24.sh: their 10.2 arms get STRATA_ROCM_ROOT / ROCM_PATH from the arm env (tools/pancake/abtest.py; the port's abtest.py needs the patch abtest-rocm-root-p24.patch first).
# sourced by every stage
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/rc27wt || exit 1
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
export SPEC_EXE=/home/dan/clone-of-d/pancake-box/leads-test/build-rc27-102/strata
export STRATA_ROCM_ROOT=/opt/rocm/core-10.2 INK_ROCM=/opt/rocm/core-10.2   # nb102: the harness (STRATA_ROCM_ROOT) and the Inkling scripts (INK_ROCM) must not fall back to core-10.0
case "$LD_LIBRARY_PATH" in /opt/rocm/core-10.2/lib*) ;; *) echo "ERROR: env-rc27-102.sh without core-10.2 on LD_LIBRARY_PATH"; exit 1;; esac
