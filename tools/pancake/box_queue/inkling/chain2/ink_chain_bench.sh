#!/bin/sh
# ink_all_bench.sh (stage inkallbench): decode speed of the merged Inkling switches with the engine's own bench mode (no server, no HTTP), the way ink_bench_native.sh / ink_r2_bench.sh measure:
#   strata-inkling --bench --native <pack> --max-context 131072 --vram-experts-gb <fit> --draft off --prompt-len N --gen 256
# One FRESH engine process per (arm, prompt length, repetition).  Arms (INK_ALL_ARMS, default "stock fuse63 gqa best lossy trace stock"; arm names as in ink_all_arms.sh; the second 'stock' is recorded
# as stocklate: the drift check): stock; fuse63 (all exact DEC_FUSE bits); gqa (GQA_SHARED alone); best (fuse63 + GQA_SHARED: by the combination rules DEC_FUSE bit 4 is not used on the global visits of a
# one-token step); lossy (best + KV_INT8: bit 2 is cleared by the rules); trace (ROUTE_TRACE: a cost check).  Any other name of ink_all_arms.sh works (f<bits>, int8, ecapbest: ecapbest needs DFlash 2
# and does nothing with --draft off).  Lengths INK_LENS (default "4096 32768 65536 118000"), reps INK_REPS (3), INK_GEN (256), INK_MODEL (SQ-10), INK_KV (unset = auto FP16 KV).
# Run this stage only AFTER stage inkallparity passed: a fusion that is not bit-exact is not a speed candidate; gqa / best / lossy are NOT bit-exact, their speed needs the Inkling gate plan.
# Output: $RES/inkall-bench-<model>.csv (same columns as inkbase: arm,len,rep,rc,prefill_ppts,prefill_s,decode_tps,decode_s,kv,raw) and .summary.txt (ink_native_summary.py: the results/inkbase summary
# format), logs in $RES/inkall-bench-<model>/.  Judge fast-regime rows only; the decode tok/s of an arm against the MEAN of stock and stocklate.  Resumable.  Last line: INKALLBENCH_DONE rc=N.
# Box job, NOT RUN (PC session 2026-12-03).  Modelled on ink_r2_bench.sh and ink_cap_bench.sh.
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/chain2/ink_chain_common.sh
. $IKC/ink_chain_arms.sh
ARMS=${INK_ALL_ARMS:-"stockbin stock fuse63 gqa best lossy trace stocklate stockbinlate"}; LENS=${INK_LENS:-"4096 32768 65536 118000"}; REPS=${INK_REPS:-3}; GEN=${INK_GEN:-256}
TAG=${INK_TAG:-inkall}
CSV=$RES/$TAG-bench-$INK_MODEL.csv; LOGD=$RES/$TAG-bench-$INK_MODEL
finish() { echo "INKCHAINBENCH_DONE tag=$TAG rc=$1"; echo "$1" > "$RES/${TAG}bench.rc"; exit "$1"; }
[ -x "$BIN" ] || { say "ERROR: $BIN missing"; finish 2; }
[ -x "$STOCK_BIN" ] || { say "ERROR: $STOCK_BIN missing (stage inkbuildall copies it)"; finish 2; }
[ -f "$MODEL.ok" ] || { say "ERROR: pack not verified (stage inkdl)"; finish 2; }
grep -q -F "combination: bit-exact against the stock build = " "$BIN" || { say "ERROR: $BIN has no ink-all code (stage inkbuildall)"; finish 2; }
pack_where
[ "$HDDPACK" = 0 ] || [ "${INK_ALLOW_HDD:-0}" = 1 ] || { say "ERROR: the pack / vision / drafter is still on the HDD (stage inkunpark has not run or was refused): speed numbers would include HDD reads. INK_ALLOW_HDD=1 measures anyway."; finish 2; }
[ "$(cat "$RES/inkallparity.rc" 2>/dev/null)" = 0 ] || say "WARNING: stage inkparityall has not passed (rc file: $(cat "$RES/inkallparity.rc" 2>/dev/null || echo none)); the speed numbers of the fusion arms are not trustworthy as exact"
mkdir -p "$LOGD"
KV=""; [ -n "${INK_KV:-}" ] && KV="--kv $INK_KV"
[ -s "$CSV" ] || echo "arm,len,rep,rc,prefill_ppts,prefill_s,decode_tps,decode_s,kv,raw" > "$CSV"
{ date; "$BIN" --version 2>&1 | head -1; sha256sum "$BIN" "$STOCK_BIN"; rocm-smi --showproductname --showmeminfo vram 2>&1 | grep -E "Card Series|Total Memory|Used Memory" | head -4; uname -r; readlink -f "$MODEL"; cat /sys/bus/pci/devices/*/current_link_speed 2>/dev/null | sort | uniq -c | head -3; } > "$LOGD/env.txt" 2>&1
fails=0; seen_stock=0; dead=""
for arm in $ARMS; do
  arm_def "$arm" || { say "unknown arm $arm"; continue; }
  name=$arm
  EXE=$BIN; case $arm in stockbin|stockbinlate) EXE=$STOCK_BIN;; esac
  if [ "$arm" = stock ]; then seen_stock=$((seen_stock + 1)); [ $seen_stock -ge 2 ] && name=stocklate; fi
  for n in $LENS; do
    [ "$dead" = "$name" ] && break   # an INERT arm (proof line missing) is not repeated for every length: one failure, not 8-12
    r=1
    while [ $r -le "$REPS" ]; do
      if grep -q "^$name,$n,$r,0," "$CSV"; then r=$((r + 1)); continue; fi   # resumable: a finished run is not repeated
      say "RUN $name (env [$AENV]) len=$n rep=$r"
      log=$LOGD/$name-$n-$r.log
      env $AENV timeout -k 60 3000 "$EXE" --bench --native "$MODEL" --max-context 131072 --vram-experts-gb "$VRAM_EXPERTS_GIB" $KV $AARGS --draft off --prompt-len "$n" --gen "$GEN" > "$log" 2>&1
      rc=$?
      line=$(grep '^\[bench\]' "$log" | tail -1)
      pp=$(echo "$line" | sed -n 's/.*prefill=\([0-9.]*\) ppts (\([0-9.]*\)s).*/\1/p'); ps=$(echo "$line" | sed -n 's/.*prefill=\([0-9.]*\) ppts (\([0-9.]*\)s).*/\2/p')
      dt=$(echo "$line" | sed -n 's/.*decode=\([0-9.]*\) tps agg (.*, \([0-9.]*\)s).*/\1/p'); ds=$(echo "$line" | sed -n 's/.*decode=\([0-9.]*\) tps agg (.*, \([0-9.]*\)s).*/\2/p')
      kvv=$(echo "$line" | sed -n 's/.*kv=\([a-z0-9_]*\).*/\1/p')
      proof=ok
      [ -n "$AGREP" ] && { grep -q -F "$AGREP" "$log" || proof=INERT; }
      if [ $rc -ne 0 ] || [ -z "$pp" ] || [ "$proof" = INERT ]; then fails=$((fails + 1)); say "FAILED run rc=$rc proof=$proof: $(tail -3 "$log" | tr '\n' ' ' | cut -c1-300)"; fr=$rc; [ "$fr" -eq 0 ] && fr=9; echo "$name,$n,$r,$fr,,,,,,failed-$proof" >> "$CSV"; [ "$proof" = INERT ] && { say "arm $name is INERT: its remaining runs are skipped"; dead=$name; break; }; r=$((r + 1)); [ $fails -ge 5 ] && { say "five failures: stopping"; break 3; }; continue; fi
      echo "$name,$n,$r,0,$pp,$ps,$dt,$ds,$kvv,ok" >> "$CSV"
      say "  $line"
      r=$((r + 1))
      sleep 5
    done
  done
done
"$PYV" -I "$IK/ink_native_summary.py" "$CSV" | tee "$RES/$TAG-bench-$INK_MODEL.summary.txt"
[ $fails -eq 0 ] && finish 0 || finish 1
