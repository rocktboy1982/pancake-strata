#!/bin/sh
# ink_bench_native.sh (stage inkbase): STOCK BASELINE of Inkling-2-Mini on the RX 7900 XT with the engine's own bench mode (no server, no tokenizer, no HTTP):
#   strata-inkling --bench --native <pack> --max-context 131072 --vram-experts-gb 9.81 --draft off|dflash2 --prompt-len N --gen 256
# One FRESH engine process per (arm, prompt length, repetition). The [bench] line gives prefill ppts (prompt tokens/s) and decode tps at the context N (the 256 tokens after the read).
# Arms: off = the stock launch of `strata launch` with drafting off (flags as setup.install_inkling2 writes them for a 20 GiB card: --max-context, --vram-experts-gb from
#       inkling_fit.place, NO --kv = auto = FP16 KV on HIP; --draft off);  dflash2 = --draft dflash2 --draft-beam 1 --draft-adapt (what inkling_kind.drafter_args adds).
# --max-context is 131072 for every arm (the stock default is 32768, too short for the 64K / 118K points; the planner reserves only a 32K window, KV pools grow on demand).
# NOTE: --bench feeds synthetic tokens: the drafter's acceptance on them is NOT representative (the HTTP bench, stage inkbasehttp, carries real prompts).
# Env: INK_MODEL (SQ-10), INK_ARMS ("off dflash2"), INK_LENS ("4096 16384 32768 65536 118000"), INK_REPS (3), INK_GEN (256), INK_KV (unset = auto; fp16|fp8 to force).
# Output: $RES/inkbase-<model>.csv and .summary.txt, per-run logs $RES/inkbase-<model>/. Last line: INKBASE_DONE rc=N.   Box job, NOT RUN (PC session 2026-12-03).
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/ink_common.sh
ARMS=${INK_ARMS:-"off dflash2"}; LENS=${INK_LENS:-"4096 16384 32768 65536 118000"}; REPS=${INK_REPS:-3}; GEN=${INK_GEN:-256}
CSV=$RES/inkbase-$INK_MODEL.csv; LOGD=$RES/inkbase-$INK_MODEL
finish() { echo "INKBASE_DONE rc=$1"; echo "$1" > "$RES/inkbase.rc"; exit "$1"; }
[ -x "$BIN" ] || { say "ERROR: $BIN missing"; finish 2; }
[ -f "$MODEL.ok" ] && [ -f "$DF2.ok" ] || { say "ERROR: pack or drafter not verified (stage inkdl)"; finish 2; }
mkdir -p "$LOGD"
KV=""; [ -n "${INK_KV:-}" ] && KV="--kv $INK_KV"
[ -s "$CSV" ] || echo "arm,len,rep,rc,prefill_ppts,prefill_s,decode_tps,decode_s,kv,raw" > "$CSV"
{ date; "$BIN" --version 2>&1 | head -1; rocm-smi --showproductname --showmeminfo vram 2>&1 | grep -E "Card Series|Total Memory|Used Memory" | head -4; uname -r; head -1 /proc/cpuinfo >/dev/null; cat /sys/bus/pci/devices/*/current_link_speed 2>/dev/null | sort | uniq -c | head -3; } > "$LOGD/env.txt" 2>&1
fails=0
for arm in $ARMS; do
  case $arm in
    off) DR="--draft off";;
    dflash2) DR="--draft dflash2 --draft-beam 1 --draft-adapt";;
    *) say "unknown arm $arm"; continue;;
  esac
  for n in $LENS; do
    r=1
    while [ $r -le "$REPS" ]; do
      if grep -q "^$arm,$n,$r,0," "$CSV"; then r=$((r + 1)); continue; fi   # resumable: a finished run is not repeated
      say "RUN $arm len=$n rep=$r"
      log=$LOGD/$arm-$n-$r.log
      timeout -k 60 3000 "$BIN" --bench --native "$MODEL" --max-context 131072 --vram-experts-gb "$VRAM_EXPERTS_GIB" $KV $DR --prompt-len "$n" --gen "$GEN" > "$log" 2>&1
      rc=$?
      line=$(grep '^\[bench\]' "$log" | tail -1)
      pp=$(echo "$line" | sed -n 's/.*prefill=\([0-9.]*\) ppts (\([0-9.]*\)s).*/\1/p'); ps=$(echo "$line" | sed -n 's/.*prefill=\([0-9.]*\) ppts (\([0-9.]*\)s).*/\2/p')
      dt=$(echo "$line" | sed -n 's/.*decode=\([0-9.]*\) tps agg (.*, \([0-9.]*\)s).*/\1/p'); ds=$(echo "$line" | sed -n 's/.*decode=\([0-9.]*\) tps agg (.*, \([0-9.]*\)s).*/\2/p')
      kvv=$(echo "$line" | sed -n 's/.*kv=\([a-z0-9_]*\).*/\1/p')
      if [ $rc -ne 0 ] || [ -z "$pp" ]; then fails=$((fails + 1)); say "FAILED run rc=$rc: $(tail -3 "$log" | tr '\n' ' ' | cut -c1-300)"; fr=$rc; [ "$fr" -eq 0 ] && fr=9; echo "$arm,$n,$r,$fr,,,,,,failed" >> "$CSV"; r=$((r + 1)); [ $fails -ge 4 ] && { say "four failures: stopping"; break 3; }; continue; fi
      echo "$arm,$n,$r,0,$pp,$ps,$dt,$ds,$kvv,ok" >> "$CSV"
      say "  $line"
      r=$((r + 1))
      sleep 5
    done
  done
done
"$PYV" -I "$IK/ink_native_summary.py" "$CSV" | tee "$RES/inkbase-$INK_MODEL.summary.txt"
[ $fails -eq 0 ] && finish 0 || finish 1
