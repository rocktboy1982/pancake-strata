#!/bin/sh
# kv_speed.sh STAGE KEY SPECNAME PMIN [SOFTSTOP_S] : the KV-width decode speed run (default fp32 vs fp16 vs fp8) on one model with the box's A/B harness,
# 3 reps (confirm tier, A B B A, --no-early-stop).  Used for the SCREEN stage (q36kv-s1: Q4_K_XL 32K/64K) and the CONFIRM stages (other models, 10K/100K).
# WRITTEN ONLY, NOT RUN.  Reads: spec $K/specs/SPECNAME.json (copied into p24wt/bench/specs), env-p24.sh.
. "$(dirname "$0")/q36kv_common.sh"
ST=${1:?stage}; KEY=${2:?key}; SP=${3:?spec}; PMIN=${4:-200}; SOFT=${5:-0}
q36kv_guard "$ST" "$KEY"
need_file "$ST" "$K/specs/$SP.json"
[ "${Q36KV_DRY:-0}" = 1 ] || cp "$K/specs/$SP.json" "$D/p24wt/bench/specs/" || fail "$ST" 2 "cannot copy the spec into p24wt"
if [ "${Q36KV_DRY:-0}" = 1 ]; then
  say "DRY: . env-p24.sh; ABTEST_SOFT_STOP_S=$SOFT; run the A/B harness on bench/specs/$SP.json --tier confirm --reps 3 --no-early-stop --regime-all --regime-prefill-min $PMIN --out $R/$ST.jsonl"
  echo 0 > "$R/$ST.rc"; echo "$ST DONE rc=0"; exit 0
fi
. "$D/env-p24.sh" || fail "$ST" 2 "env-p24.sh"
cd "$D/p24wt" || fail "$ST" 2 "no p24wt"
if [ "$SOFT" -gt 0 ] 2>/dev/null; then export ABTEST_SOFT_STOP_S=$SOFT; fi
timeout -k 100 14400 $ABTEST_PYTHON tools/pancake/abtest.py bench/specs/$SP.json --tier confirm --reps 3 --no-early-stop --regime-all --regime-prefill-min "$PMIN" --regime-retries 2 --regime-pause 10 --out "$R/$ST.jsonl" > "$R/$ST.stdout" 2>&1
rc=$?
echo "SPEED_DONE rc=$rc prefill-min=$PMIN soft-stop=$SOFT" >> "$R/$ST.stdout"
echo "$rc" > "$R/$ST.rc"; echo "$ST DONE rc=$rc"; exit $rc
