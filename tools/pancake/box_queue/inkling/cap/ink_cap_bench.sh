#!/bin/sh
# ink_cap_bench.sh (stage inkcapbench): long-context decode of Inkling-2-Mini SQ-10 on the RX 7900 XT with the engine's own bench mode, for the ink-cap attention switches, against the SAME binary's stock path:
#   strata-inkling --bench --native <pack> --max-context 131072 --vram-experts-gb 9.81 --draft off|dflash2 --prompt-len N --gen 256        (one fresh process per arm, length, repetition)
# Modelled on ink_bench_native.sh (the baseline package).  Arms and their env: ink_cap_arms.sh.  Lengths 4096 / 32768 / 65536 / 118000 (the stock decode curve of the third-party SQ-10 run:
# ~85 tok/s short, 55.9 @29.5K, 33.1 @118K).
#   drafting OFF (one-token decode attention, B=1):  stock, dec16 (STRATA_INK_DEC_SPLITS=16, MIN_CTX=0: the ink-port1 comparator), gqa, gqa32, int8, gqaint8, fp8 (--kv fp8: the shipped e4m3 comparator)
#   drafting DFLASH2 (verify windows; synthetic tokens, so the acceptance is NOT representative - the speed of the window, not of the text; real prompts: stage inkcaphttp): stock, gqa, kvcost, gqakv, ecap1, ecap2, ecap3, ecap2gqa, int8
# NOTE int8 / ecap arms are LOSSY: this stage reports speed only; quality is stage inkcapgate.
# Env: INK_ARMS_OFF, INK_ARMS_DF2, INK_LENS, INK_REPS (3), INK_GEN (256), INK_MODEL (SQ-10).
# Output: $RES/inkcap-bench-<model>.csv (+ .summary.txt via ink_native_summary.py, arm column = <arm>-<draft>), per-run logs $RES/inkcap-bench-<model>/.  Resumable.  Last line: INKCAPBENCH_DONE rc=N.   Box job, NOT RUN.
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/ink_common.sh
. $IK/cap/ink_cap_arms.sh
ARMS_OFF=${INK_ARMS_OFF:-"stock dec16 gqa gqa32 int8 gqaint8 fp8"}; ARMS_DF2=${INK_ARMS_DF2:-"stock gqa kvcost gqakv ecap1 ecap2 ecap3 ecap2gqa int8"}
LENS=${INK_LENS:-"4096 32768 65536 118000"}; REPS=${INK_REPS:-3}; GEN=${INK_GEN:-256}
CSV=$RES/inkcap-bench-$INK_MODEL.csv; LOGD=$RES/inkcap-bench-$INK_MODEL
finish() { echo "INKCAPBENCH_DONE rc=$1"; echo "$1" > "$RES/inkcapbench.rc"; exit "$1"; }
[ -x "$BIN" ] || { say "ERROR: $BIN missing"; finish 2; }
grep -q -F "STRATA_INK_GQA_SHARED=1: global-visit attention" "$BIN" || { say "ERROR: the binary has no ink-cap switches (stage inkcapmake)"; finish 2; }
[ -f "$MODEL.ok" ] && [ -f "$DF2.ok" ] || { say "ERROR: pack or drafter not verified (stage inkdl)"; finish 2; }
mkdir -p "$LOGD"
[ -s "$CSV" ] || echo "arm,len,rep,rc,prefill_ppts,prefill_s,decode_tps,decode_s,kv,raw" > "$CSV"
{ date; "$BIN" --version 2>&1 | head -1; sha256sum "$BIN"; rocm-smi --showproductname --showmeminfo vram 2>&1 | grep -E "Card Series|Total Memory|Used Memory" | head -4; uname -r; cat /sys/bus/pci/devices/*/current_link_speed 2>/dev/null | sort | uniq -c | head -3; } > "$LOGD/env.txt" 2>&1
fails=0
run_set() {   # $1 = draft (off|dflash2), $2 = arms
  case $1 in off) DR="--draft off";; dflash2) DR="--draft dflash2 --draft-beam 1 --draft-adapt";; esac
  for arm in $2; do
    arm_def "$arm" || { say "unknown arm $arm"; continue; }
    tag=$arm-$1
    for n in $LENS; do
      r=1
      while [ $r -le "$REPS" ]; do
        if grep -q "^$tag,$n,$r,0," "$CSV"; then r=$((r + 1)); continue; fi
        say "RUN $tag len=$n rep=$r"
        log=$LOGD/$tag-$n-$r.log
        env $AENV timeout -k 60 3000 "$BIN" --bench --native "$MODEL" --max-context 131072 --vram-experts-gb "$VRAM_EXPERTS_GIB" $AARGS $DR --prompt-len "$n" --gen "$GEN" > "$log" 2>&1
        rc=$?
        line=$(grep '^\[bench\]' "$log" | tail -1)
        pp=$(echo "$line" | sed -n 's/.*prefill=\([0-9.]*\) ppts (\([0-9.]*\)s).*/\1/p'); ps=$(echo "$line" | sed -n 's/.*prefill=\([0-9.]*\) ppts (\([0-9.]*\)s).*/\2/p')
        dt=$(echo "$line" | sed -n 's/.*decode=\([0-9.]*\) tps agg (.*, \([0-9.]*\)s).*/\1/p'); ds=$(echo "$line" | sed -n 's/.*decode=\([0-9.]*\) tps agg (.*, \([0-9.]*\)s).*/\2/p')
        kvv=$(echo "$line" | sed -n 's/.*kv=\([a-z0-9_]*\).*/\1/p')
        inert=""; [ -n "$AGREP" ] && ! grep -q -F "$AGREP" "$log" && inert=INERT
        if [ $rc -ne 0 ] || [ -z "$pp" ]; then fails=$((fails + 1)); say "FAILED run rc=$rc: $(tail -3 "$log" | tr '\n' ' ' | cut -c1-300)"; fr=$rc; [ "$fr" -eq 0 ] && fr=9; echo "$tag,$n,$r,$fr,,,,,,failed" >> "$CSV"; r=$((r + 1)); [ $fails -ge 5 ] && { say "five failures: stopping"; return 1; }; continue; fi
        echo "$tag,$n,$r,0,$pp,$ps,$dt,$ds,$kvv,ok$inert" >> "$CSV"
        say "  $line $inert"
        r=$((r + 1))
        sleep 5
      done
    done
  done
  return 0
}
run_set off "$ARMS_OFF" && run_set dflash2 "$ARMS_DF2"
"$PYV" -I "$IK/ink_native_summary.py" "$CSV" | tee "$RES/inkcap-bench-$INK_MODEL.summary.txt"
grep -c "okINERT" "$CSV" | sed 's/^/INERT runs (an arm whose switch printed no proof line, not a result): /'
[ $fails -eq 0 ] && finish 0 || finish 1
