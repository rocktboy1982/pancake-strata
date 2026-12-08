#!/bin/sh
# ink_fuse_bench.sh (stage inkfusebench): decode speed of STRATA_INK_DEC_FUSE with the engine's own bench mode (no server, no HTTP), the way ink_bench_native.sh measures the baseline:
#   strata-inkling --bench --native <pack> --max-context 131072 --vram-experts-gb <fit> --draft off --prompt-len N --gen 256
# One FRESH engine process per (arm, prompt length, repetition).  Arms (INK_FUSE_ARMS, default "0 1 2 4 8 16 31 0"): the value is STRATA_INK_DEC_FUSE; arm 0 appears twice (first and last:
# the drift check, the second one is recorded as arm f0late).  Run this stage only AFTER stage inkfuseparity passed (rc 0): a fusion that is not bit-exact is not a speed candidate.
# Lengths (INK_LENS, default "4096 32768"): the decode of the fusions that touch only the visit plumbing (1, 2, 8, 16) is context independent; the attention bit (4) matters at 32768.
# Reps INK_REPS (3), INK_GEN (256), INK_MODEL (SQ-10), INK_KV (unset = auto FP16 KV).  Output: $RES/inkfuse-<model>.csv (same columns as inkbase: arm,len,rep,rc,prefill_ppts,prefill_s,decode_tps,
# decode_s,kv,raw; arm names f<bits>) and .summary.txt (ink_native_summary.py), logs in $RES/inkfuse-<model>/.  Judge fast-regime rows only; the decode tok/s of an arm against the
# MEAN of f0 and f0late.  Last line: INKFUSEBENCH_DONE rc=N.   Box job, NOT RUN (PC session 2026-12-03).
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/ink_common.sh
ARMS=${INK_FUSE_ARMS:-"0 1 2 4 8 16 31 0"}; LENS=${INK_LENS:-"4096 32768"}; REPS=${INK_REPS:-3}; GEN=${INK_GEN:-256}
CSV=$RES/inkfuse-$INK_MODEL.csv; LOGD=$RES/inkfuse-$INK_MODEL
finish() { echo "INKFUSEBENCH_DONE rc=$1"; echo "$1" > "$RES/inkfusebench.rc"; exit "$1"; }
[ -x "$BIN" ] || { say "ERROR: $BIN missing"; finish 2; }
[ -f "$MODEL.ok" ] || { say "ERROR: pack not verified (stage inkdl)"; finish 2; }
grep -q "STRATA_INK_DEC_FUSE=%u: exact decode fusions on" "$BIN" || { say "ERROR: $BIN has no ink-fuse code (stage inkfusemake)"; finish 2; }
[ "$(cat "$RES/inkfuseparity.rc" 2>/dev/null)" = 0 ] || say "WARNING: stage inkfuseparity has not passed (rc file: $(cat "$RES/inkfuseparity.rc" 2>/dev/null || echo none)); the speed numbers are not trustworthy as exact"
mkdir -p "$LOGD"
KV=""; [ -n "${INK_KV:-}" ] && KV="--kv $INK_KV"
[ -s "$CSV" ] || echo "arm,len,rep,rc,prefill_ppts,prefill_s,decode_tps,decode_s,kv,raw" > "$CSV"
{ date; "$BIN" --version 2>&1 | head -1; rocm-smi --showproductname --showmeminfo vram 2>&1 | grep -E "Card Series|Total Memory|Used Memory" | head -4; uname -r; } > "$LOGD/env.txt" 2>&1
fails=0; seen_zero=0
for bits in $ARMS; do
  arm=f$bits
  if [ "$bits" = 0 ]; then seen_zero=$((seen_zero + 1)); [ $seen_zero -ge 2 ] && arm=f0late; fi
  for n in $LENS; do
    r=1
    while [ $r -le "$REPS" ]; do
      if grep -q "^$arm,$n,$r,0," "$CSV"; then r=$((r + 1)); continue; fi   # resumable: a finished run is not repeated
      say "RUN $arm (STRATA_INK_DEC_FUSE=$bits) len=$n rep=$r"
      log=$LOGD/$arm-$n-$r.log
      env STRATA_INK_DEC_FUSE="$bits" timeout -k 60 3000 "$BIN" --bench --native "$MODEL" --max-context 131072 --vram-experts-gb "$VRAM_EXPERTS_GIB" $KV --draft off --prompt-len "$n" --gen "$GEN" > "$log" 2>&1
      rc=$?
      line=$(grep '^\[bench\]' "$log" | tail -1)
      pp=$(echo "$line" | sed -n 's/.*prefill=\([0-9.]*\) ppts (\([0-9.]*\)s).*/\1/p'); ps=$(echo "$line" | sed -n 's/.*prefill=\([0-9.]*\) ppts (\([0-9.]*\)s).*/\2/p')
      dt=$(echo "$line" | sed -n 's/.*decode=\([0-9.]*\) tps agg (.*, \([0-9.]*\)s).*/\1/p'); ds=$(echo "$line" | sed -n 's/.*decode=\([0-9.]*\) tps agg (.*, \([0-9.]*\)s).*/\2/p')
      kvv=$(echo "$line" | sed -n 's/.*kv=\([a-z0-9_]*\).*/\1/p')
      proof=ok
      [ "$bits" != 0 ] && { grep -q "STRATA_INK_DEC_FUSE=$bits: exact decode fusions on" "$log" || proof=INERT; }
      if [ $rc -ne 0 ] || [ -z "$pp" ] || [ "$proof" = INERT ]; then fails=$((fails + 1)); say "FAILED run rc=$rc proof=$proof: $(tail -3 "$log" | tr '\n' ' ' | cut -c1-300)"; fr=$rc; [ "$fr" -eq 0 ] && fr=9; echo "$arm,$n,$r,$fr,,,,,,failed-$proof" >> "$CSV"; r=$((r + 1)); [ $fails -ge 4 ] && { say "four failures: stopping"; break 3; }; continue; fi
      echo "$arm,$n,$r,0,$pp,$ps,$dt,$ds,$kvv,ok" >> "$CSV"
      say "  $line"
      r=$((r + 1))
      sleep 5
    done
  done
done
"$PYV" -I "$IK/ink_native_summary.py" "$CSV" | tee "$RES/inkfuse-$INK_MODEL.summary.txt"
[ $fails -eq 0 ] && finish 0 || finish 1
