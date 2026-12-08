#!/bin/sh
# ink_fast_screen.sh (stage inkfastscreen) = STAGE 1 of the GFX11_FAST decomposition: PREFILL-ONLY screen, no KL.
# Engine bench mode, one fresh process per (arm, prompt length, repetition), the way inkp1triage2 measured the bundle:
#   ink-fast.bin --bench --native <pack> --max-context 131072 --vram-experts-gb <fit> --draft off --prompt-len N --gen 16
# Arms (INK_FAST_ARMS): stockbin (the shipped binary), stock (ink-fast.bin, nothing set), chunk, swa, glob, ctrl, flush, bundle (STRATA_INK_GFX11_FAST=1), stocklate (drift control).
# Lengths 4096 32768 (INK_FAST_LENS), n=2 (INK_FAST_REPS).  --gen 16: only the prefill number is read (the decode of 16 tokens just ends the run; INK_FAST_GEN to change).
# Controls: stock vs stocklate vs stockbin must agree within ~5% (inkp1triage2: within ~1%); an arm is judged against the MEAN of stock and stocklate.
# Per run the proof lines of the arm must ALL be in the engine log (else INERT: the run counts as failed and the arm is skipped).  Resumable (finished rows are not repeated).
# Output: $FRES/screen.csv (arm,len,rep,rc,prefill_ppts,prefill_s,decode_tps,decode_s,kv,raw), $FRES/screen-report.txt (mean prefill per arm and length, % vs control mean, GAIN list),
#         $FRES/screen-chunk-notes.txt (the engine's chunk lines of the first stock and first chunk log: what the shipped chunk really is), logs in $FRES/screen/.  Last line INKFASTSCREEN_DONE rc=N; rc file $RES/inkfastscreen.rc.
# GAIN rule (PROPOSED, a screen not a verdict): mean prefill >= +10% over the control mean at BOTH lengths.  KL_ARMS= line of the report = the GAIN arms (+ nothing else) = the input of stage inkfastkl.
# ESTIMATE (not measured; inkp1triage2 averaged 56 s per run including 64K/118K runs; 4K and 32K are shorter): 9 arms x 2 lengths x 2 reps = 36 runs x 30-50 s = ~20-30 min.  Box job, NOT RUN.
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/fast/ink_fast_common.sh
ARMS=${INK_FAST_ARMS:-"stockbin stock chunk swa glob ctrl flush bundle stocklate"}; LENS=${INK_FAST_LENS:-"4096 32768"}; REPS=${INK_FAST_REPS:-2}; GEN=${INK_FAST_GEN:-16}
CSV=$FRES/screen.csv; LOGD=$FRES/screen; REP=$FRES/screen-report.txt
finish() { echo "INKFASTSCREEN_DONE rc=$1"; echo "$1" > "$RES/inkfastscreen.rc"; exit "$1"; }
ff_guard || finish 2
mkdir -p "$LOGD"
[ -s "$CSV" ] || echo "arm,len,rep,rc,prefill_ppts,prefill_s,decode_tps,decode_s,kv,raw" > "$CSV"
{ date; "$BIN" --version 2>&1 | head -1; sha256sum "$BIN" "$STOCK_BIN"; rocm-smi --showproductname --showmeminfo vram 2>&1 | grep -E "Card Series|Total Memory|Used Memory" | head -4; uname -r; readlink -f "$MODEL"; cat /sys/bus/pci/devices/*/current_link_speed 2>/dev/null | sort | uniq -c; } > "$FRES/screen-env.txt" 2>&1
fails=0; seen_stock=0; dead=""
for arm in $ARMS; do
  fast_arm_def "$arm" || { say "unknown arm $arm"; continue; }
  name=$arm
  EXE=$BIN; case $arm in stockbin|stockbinlate) EXE=$STOCK_BIN;; esac
  if [ "$arm" = stock ]; then seen_stock=$((seen_stock + 1)); [ $seen_stock -ge 2 ] && name=stocklate; fi
  for n in $LENS; do
    [ "$dead" = "$name" ] && break
    r=1
    while [ $r -le "$REPS" ]; do
      if grep -q "^$name,$n,$r,0," "$CSV"; then r=$((r + 1)); continue; fi
      say "RUN $name (env [$AENV]) len=$n rep=$r"
      log=$LOGD/$name-$n-$r.log
      env $AENV timeout -k 60 3000 "$EXE" --bench --native "$MODEL" --max-context 131072 --vram-experts-gb "$VRAM_EXPERTS_GIB" --draft off --prompt-len "$n" --gen "$GEN" > "$log" 2>&1
      rc=$?
      line=$(grep '^\[bench\]' "$log" | tail -1)
      pp=$(echo "$line" | sed -n 's/.*prefill=\([0-9.]*\) ppts (\([0-9.]*\)s).*/\1/p'); ps=$(echo "$line" | sed -n 's/.*prefill=\([0-9.]*\) ppts (\([0-9.]*\)s).*/\2/p')
      dt=$(echo "$line" | sed -n 's/.*decode=\([0-9.]*\) tps agg (.*, \([0-9.]*\)s).*/\1/p'); ds=$(echo "$line" | sed -n 's/.*decode=\([0-9.]*\) tps agg (.*, \([0-9.]*\)s).*/\2/p')
      kvv=$(echo "$line" | sed -n 's/.*kv=\([a-z0-9_]*\).*/\1/p')
      miss=$(proofs_missing "$AGREPL" "$log")
      if [ $rc -ne 0 ] || [ -z "$pp" ] || [ -n "$miss" ]; then
        fails=$((fails + 1)); say "FAILED run rc=$rc proofs-missing=[$miss]: $(tail -3 "$log" | tr '\n' ' ' | cut -c1-300)"
        fr=$rc; [ "$fr" -eq 0 ] && fr=9
        echo "$name,$n,$r,$fr,,,,,,failed" >> "$CSV"
        if [ -n "$miss" ]; then dead=$name; break; fi    # INERT: one failure per arm, the next arm
        r=$((r + 1)); continue
      fi
      echo "$name,$n,$r,0,$pp,$ps,$dt,$ds,$kvv,ok" >> "$CSV"
      say "  $line"
      r=$((r + 1))
      sleep 5
    done
  done
done
for _a in stock chunk bundle; do _l=$(ls "$LOGD/$_a-"*-1.log 2>/dev/null | head -1); [ -n "$_l" ] && { echo "== $_l"; grep -a -i -E "chunk|ink-halo|dispatch guard|SWA KV ring|combination" "$_l" | head -12; }; done > "$FRES/screen-chunk-notes.txt" 2>&1
# report: mean prefill per (arm,len), % against the mean of stock and stocklate, GAIN list
awk -F, 'NR > 1 && $4 == 0 && $5 != "" { k = $1 SUBSEP $2; s[k] += $5; c[k]++; arms[$1] = 1; lens[$2] = 1 }
  END {
    nl = 0; for (l in lens) ll[++nl] = l + 0
    for (i = 1; i <= nl; i++) for (j = i + 1; j <= nl; j++) if (ll[j] < ll[i]) { t = ll[i]; ll[i] = ll[j]; ll[j] = t }
    printf "%-10s", "arm"; for (i = 1; i <= nl; i++) printf " %12s", "ppts@" ll[i] "(%)"; printf "\n"
    for (i = 1; i <= nl; i++) { k1 = "stock" SUBSEP ll[i]; k2 = "stocklate" SUBSEP ll[i]
      if (c[k1] && c[k2]) ctl[ll[i]] = (s[k1] / c[k1] + s[k2] / c[k2]) / 2; else if (c[k1]) ctl[ll[i]] = s[k1] / c[k1]
      if (c[k1] && c[k2]) { d = (s[k1] / c[k1] - s[k2] / c[k2]) / ctl[ll[i]] * 100; if (d < 0) d = -d; if (d > 5) drift = drift " L" ll[i] ":" sprintf("%.1f%%", d) } }
    ord = "stockbin stock stocklate chunk swa glob ctrl flush bundle attn attnchunk noctrl nochunk gqa-chunk"; na = split(ord, an, " ")
    gain = ""
    for (a = 1; a <= na; a++) { nm = an[a]; if (!(nm in arms)) continue
      printf "%-10s", nm; ok = 1; seen = 0
      for (i = 1; i <= nl; i++) { k = nm SUBSEP ll[i]
        if (!c[k]) { printf " %12s", "n/a"; ok = 0; continue }
        m = s[k] / c[k]; pc = ctl[ll[i]] ? (m / ctl[ll[i]] - 1) * 100 : 0
        printf " %7.0f(%+4.0f%%)", m, pc; seen++; if (pc < 10) ok = 0 }
      printf "   n=%s\n", c[nm SUBSEP ll[1]] + 0
      if (ok && seen == nl && nm != "stock" && nm != "stocklate" && nm != "stockbin") gain = gain " " nm }
    print "CONTROL DRIFT stock vs stocklate > 5%:" (drift == "" ? " none" : drift)
    print "KL_ARMS=" substr(gain, 2)
  }' "$CSV" | tee "$REP"
echo "GAIN rule (PROPOSED): mean prefill >= +10% vs the mean of stock and stocklate at every length; the numbers above are MEASURED on the box when this stage has run, otherwise absent" >> "$REP"
"$PYV" -I "$IK/ink_native_summary.py" "$CSV" > "$FRES/screen-summary.txt" 2>&1
say "report: $REP"
[ $fails -eq 0 ] && finish 0 || finish 1
