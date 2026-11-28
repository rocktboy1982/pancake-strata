#!/bin/sh
# port session queue of 2026-11-28 15:00: confirm 315, screens 308 309 313 314 on the merged build (dev/merge).  Its name makes the other waiters yield.
cd /home/dan/clone-of-d/src/port-v0223/wt/dev-merge || exit 1
export PATH=/opt/rocm/core-10.0/bin:$PATH LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib HIP_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
export ABTEST_PYTHON=/home/dan/clone-of-d/src/Strata-win/.venv/bin/python ABTEST_PREREAD=2 ABTEST_SETTLE_AFTER_LONG_S=120
O=/home/dan/auto-runs/port0223; L=$O/chain.log
echo "START chain6 $(date +%F_%T) head $(git rev-parse --short HEAD) strata $(sha256sum build-hip/strata | cut -c1-16)" >> $L
sleep 180
run() { # id spec limit_s abtest-options...
  id=$1; spec=$2; lim=$3; shift 3
  if [ -e $O/CHAIN6_STOP ]; then echo "SKIP $id (CHAIN6_STOP)" >> $L; return; fi
  echo "START $id $(date +%F_%T)" >> $L
  timeout -k 100 $lim $ABTEST_PYTHON tools/pancake/abtest.py bench/specs/$spec.json "$@" --out $O/$id.jsonl > $O/$id.stdout 2>&1
  echo "END $id rc=$? $(date +%T)" >> $L
  sleep 60
}
run s315 315-v0223-confirm-profile-combine 14400 --tier confirm --block 3 --warmup 1 --outlier robust --reclaim-max 3 --reps 5 --no-early-stop
SCREEN="--tier screen --regime-all --regime-prefill-min 0 --regime-pause 60"
run s308b 308-v0223-port-flags-a 12600 $SCREEN
run s309b 309-v0223-port-flags-b 12600 $SCREEN
run s313 313-v0223-q2-prompt-tail 5400 $SCREEN
run s314 314-v0223-s9-no-tail-chunk 3600 $SCREEN
echo CHAIN6_DONE >> $L
