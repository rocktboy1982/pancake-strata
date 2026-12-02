# screenp.sh: source AFTER env-mrg.sh (or env-mrg102.sh).  screenp NAME SPEC PMIN = the screen() recipe of env-mrg.sh with the cold-64K floor PMIN given.
# Why: an untuned (hipBLASEx), hipBLASLt-heuristic or hipBLASLt-for-f16 arm may truly run below the 2000 tok/s floor that screen() computes for a long64k spec;
# with --regime-all that start would be paused and redone as a "slow box" and the arm never reported.  PMIN 1000 only has to catch a broken box.
screenp() {
  timeout -k 100 14400 $ABTEST_PYTHON tools/pancake/abtest.py bench/specs/$2.json --tier screen --regime-all --regime-prefill-min $3 --regime-retries 2 --regime-pause 10 --out $D/results/$1.jsonl > $D/results/$1.stdout 2>&1
  rc=$?; echo "SCREEN_DONE rc=$rc prefill-min=$3" >> $D/results/$1.stdout; return $rc
}
