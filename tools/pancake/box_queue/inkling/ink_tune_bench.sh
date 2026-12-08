#!/bin/sh
# ink_tune_bench.sh (stage inktunebench): PREFILL A/B of the hipBLASLt route of the Inkling engine on the RX 7900 XT, same harness and CSV as ink_bench_native.sh (stage inkbase).
#   engine --bench --native <pack> --max-context 131072 --vram-experts-gb <fit> --draft off --prompt-len N --gen G   (fresh process per arm, length, repetition)
# FACTS the arms are built on (code read 2026-12-03, engine 0.1.72):
#   * The Inkling engine uses hipBLASLt on gfx1100 ONLY with STRATA_HIPBLASLT=1 (ink_hip_blaslt.hpp: default off on RDNA3/3.5, on for RDNA4); it takes the library heuristic (top valid of 4), no table.
#   * The engine does NOT read STRATA_HIPBLASLT_TUNING (that loader is in the Qwen engine, src/prefill/gemm.cu).  So the arm `lttab` can only run on a binary that has a loader: this script
#     tests the binary for the loader's log text ("hipBLASLt tuning enabled") and SKIPS lttab (writes SKIPPED to the proof file) when it is absent.  After a loader port, the variable to use is
#     STRATA_HIPBLASLT_TUNING=<table> (the same name as the Qwen engine), set here.
# Arms (INK_ARMS, default "base lt lttab"; an arm may carry a chunk suffix @N = STRATA_INK_MAX_PREFILL_CHUNK=N, e.g. base@16384; default chunk on this card = 8192):
#   base    no switch (native WMMA kernels, blasLt=0)
#   lt      STRATA_HIPBLASLT=1  (hipBLASLt, library heuristic: the untuned route)
#   lttab   STRATA_HIPBLASLT=1 STRATA_HIPBLASLT_TUNING=$TABLE   (TABLE = $D/tuneink100/gfx1100-hipblaslt-100401.txt, or tuneink102 when INK_ROCM=/opt/rocm/core-10.2)
# Env: INK_TAG (suffix of the csv / folder names, e.g. -r102), INK_MODEL (SQ-10), INK_ARMS, INK_LENS ("4096 16384 32768 65536 118000"), INK_REPS (3), INK_GEN (32: prefill is the object, decode is unchanged), INK_ROCM (/opt/rocm/core-10.0), INK_KV (unset = auto).
# Output: $RES/inktunebench-<model>.csv (same columns as inkbase: arm,len,rep,rc,prefill_ppts,prefill_s,decode_tps,decode_s,kv,raw), .summary.txt (ink_native_summary.py), per-run logs in
#   $RES/inktunebench-<model>/, proof.txt (blasLt flag and table line found in each run's log: an arm without its proof line did not run its switch).  Last line: INKTUNEBENCH_DONE rc=N.
# Reading: base vs lt = does the untuned hipBLASLt beat the native WMMA at all; lt vs lttab = what a table adds.  Judge only runs of the same regime (cold-start prefill), medians of 3.
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/ink_common.sh
ARMS=${INK_ARMS:-"base lt lttab"}; LENS=${INK_LENS:-"4096 16384 32768 65536 118000"}; REPS=${INK_REPS:-3}; GEN=${INK_GEN:-32}
TAG=${INK_TAG:-}
CSV=$RES/inktunebench-$INK_MODEL$TAG.csv; LOGD=$RES/inktunebench-$INK_MODEL$TAG; PROOF=$LOGD/proof.txt
finish() { echo "INKTUNEBENCH_DONE rc=$1"; echo "$1" > "$RES/inktunebench.rc"; exit "$1"; }
[ -x "$BIN" ] || { say "ERROR: $BIN missing"; finish 2; }
[ -f "$MODEL.ok" ] && [ -f "$DF2.ok" ] || { say "ERROR: pack or drafter not verified (stage inkdl)"; finish 2; }
mkdir -p "$LOGD"
case "$INK_ROCM" in
  *core-10.2*) TABLE=$D/tuneink102/gfx1100-hipblaslt-100500.txt;;
  *)           TABLE=$D/tuneink100/gfx1100-hipblaslt-100401.txt;;
esac
HAS_LOADER=0
if grep -a -q 'hipBLASLt tuning enabled' "$BIN" 2>/dev/null; then HAS_LOADER=1; fi
KV=""; [ -n "${INK_KV:-}" ] && KV="--kv $INK_KV"
[ -s "$CSV" ] || echo "arm,len,rep,rc,prefill_ppts,prefill_s,decode_tps,decode_s,kv,raw" > "$CSV"
{ date; "$BIN" --version 2>&1 | head -1; echo "ROCm tree $INK_ROCM ; table file $TABLE exists=$([ -f "$TABLE" ] && echo yes || echo no) ; engine has a table loader=$HAS_LOADER"; \
  rocm-smi --showproductname --showmeminfo vram 2>&1 | grep -E "Card Series|Total Memory|Used Memory" | head -4; uname -r; } > "$LOGD/env.txt" 2>&1
fails=0
for armc in $ARMS; do
  arm=${armc%%@*}; chunk=""; case "$armc" in *@*) chunk=${armc#*@};; esac
  ENVS=""
  case $arm in
    base)  ENVS="";;
    lt)    ENVS="STRATA_HIPBLASLT=1";;
    lttab)
      if [ $HAS_LOADER -ne 1 ]; then say "arm $armc: SKIPPED, this engine binary has no hipBLASLt table loader (see header)"; echo "$armc SKIPPED no loader in $BIN" >> "$PROOF"; continue; fi
      if [ ! -f "$TABLE" ]; then say "arm $armc: SKIPPED, no table $TABLE (run stage inktune first)"; echo "$armc SKIPPED no table $TABLE" >> "$PROOF"; continue; fi
      ENVS="STRATA_HIPBLASLT=1 STRATA_HIPBLASLT_TUNING=$TABLE";;
    *) say "unknown arm $armc"; continue;;
  esac
  [ -n "$chunk" ] && ENVS="$ENVS STRATA_INK_MAX_PREFILL_CHUNK=$chunk"
  for n in $LENS; do
    r=1
    while [ $r -le "$REPS" ]; do
      if grep -q "^$armc,$n,$r,0," "$CSV"; then r=$((r + 1)); continue; fi   # resumable
      say "RUN $armc len=$n rep=$r  env: ${ENVS:-none}"
      log=$LOGD/$armc-$n-$r.log
      env $ENVS timeout -k 60 3000 "$BIN" --bench --native "$MODEL" --max-context 131072 --vram-experts-gb "$VRAM_EXPERTS_GIB" $KV --draft off --prompt-len "$n" --gen "$GEN" > "$log" 2>&1
      rc=$?
      line=$(grep '^\[bench\]' "$log" | tail -1)
      pp=$(echo "$line" | sed -n 's/.*prefill=\([0-9.]*\) ppts (\([0-9.]*\)s).*/\1/p'); ps=$(echo "$line" | sed -n 's/.*prefill=\([0-9.]*\) ppts (\([0-9.]*\)s).*/\2/p')
      dt=$(echo "$line" | sed -n 's/.*decode=\([0-9.]*\) tps agg (.*, \([0-9.]*\)s).*/\1/p'); ds=$(echo "$line" | sed -n 's/.*decode=\([0-9.]*\) tps agg (.*, \([0-9.]*\)s).*/\2/p')
      kvv=$(echo "$line" | sed -n 's/.*kv=\([a-z0-9_]*\).*/\1/p')
      bl=$(grep -o 'blasLt=[01]' "$log" | head -1); tb=$(grep -m1 'hipBLASLt tuning enabled' "$log" | cut -c1-120); ch=$(grep -m1 'dispatch guard: max_prefill_chunk' "$log" | cut -c1-80)
      echo "$armc len=$n rep=$r rc=$rc ${bl:-blasLt=?} | $ch | ${tb:-no table line}" >> "$PROOF"
      if [ $rc -ne 0 ] || [ -z "$pp" ]; then fails=$((fails + 1)); say "FAILED run rc=$rc: $(tail -3 "$log" | tr '\n' ' ' | cut -c1-300)"; fr=$rc; [ "$fr" -eq 0 ] && fr=9; echo "$armc,$n,$r,$fr,,,,,,failed" >> "$CSV"; r=$((r + 1)); [ $fails -ge 4 ] && { say "four failures: stopping"; break 3; }; continue; fi
      echo "$armc,$n,$r,0,$pp,$ps,$dt,$ds,$kvv,ok" >> "$CSV"
      say "  $line  ${bl:-blasLt=?}"
      r=$((r + 1))
      sleep 5
    done
  done
done
"$PYV" -I "$IK/ink_native_summary.py" "$CSV" | tee "$RES/inktunebench-$INK_MODEL$TAG.summary.txt"
[ $fails -eq 0 ] && finish 0 || finish 1
