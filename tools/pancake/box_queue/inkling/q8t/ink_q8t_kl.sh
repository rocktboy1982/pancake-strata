#!/bin/sh
# ink_q8t_kl.sh (stage inkq8kl) = THE ONE FOLLOW-UP of the Inkling Q8 trunk / Q8 unembedding lead: ONE token-forcing KL run at ONE length (default 32768) for the arms that gained decode speed in stage inkq8screen.
# The engine's native --dump-ref / --kld-eval (ink_main.cpp), exactly as the klgate stage of the inkcmb package and stage inkfastkl did it:
#   reference logits dumped ONCE with the STOCK binary (bin/stock-inkling.bin) over the real-text id prompt of L ids: prefill in 2048-chunks, then the LAST 512 positions ONE TOKEN AT A TIME
#   (INK_DUMP_CHUNK_TAIL=1), every 4th kept (128 rows x 200058 floats); each arm re-scores the same tokens with INK_KLD_CHUNK_TAIL=1 and prints Mean KLD / Top-1 / dNLL.
#   The scored tail runs one token at a time = the B = 1 decode path, where the Q8 trunk and the Q8 unembedding act (the prefill part of the prompt is BF16 in every arm).
#   IDS FILES: passed WITHOUT the trailing newline (tr -d, copy $QRES/kl/ids-L.nonl): the engine's id-list parser fails on the final newline (the failure of the first inkcmb KL stage).
#   REF REUSE: if $RES/inkfast/kl/ref-L<L>.bin or $RES/inkcmb/klgate/ref-L<L>.bin exists (same stock binary, same ids-L.txt of stage inkcmbids) it is copied instead of dumped again (saves ~8 min at 32768);
#   INK_Q8T_REF_REUSE=0 forces a new dump.
# Arms: controls stockbin, stock2 (floor: must be KLD 0), then INK_Q8T_KL_ARMS (default: the KL_ARMS= line of $QRES/screen-report.txt, i.e. the arms that gained decode speed; if the screen found none the stage says so and
#   exits 0 without a GPU run: a lossy switch without a speed gain is not scored; name the arms in INK_Q8T_KL_ARMS to score them anyway).  Env INK_Q8T_KL_LEN (32768), INK_Q8T_KL_TAIL (512), INK_Q8T_KL_STRIDE (4).
# Class of a LOSSY weight quantisation (PROPOSED, UNVERIFIED: no accuracy margin exists for Inkling): LOW = KLD <= 1e-3, MID = KLD <= 1e-2, HIGH above; top-1 and dNLL are REPORTED (one flip of 128 rows = 0.78 pt).
#   NOOP = the engine said "unembedding left unchanged" (the arm must score the stock floor, KLD 0).  EXACT is not a class here: every q8 arm changes weights.
# Numbers MEASURED earlier at 32768 (inkcmbkl, same ids and ref): gqa 4.44e-4 / 97.66% / +0.0045; dec16 3.93e-4 / 99.22%; gfx11fast bundle 2.35e-3 / 96.88% / -0.0114; fuse bits exact (KLD 0).
#   THIRD-PARTY (a Strix Halo, verify-width KLD, comment in ink_hip_strixhalo_cfg.hpp): Q8_G32 trunk 0.007 prose / 0.006 code, SF4 trunk 0.027 / 0.018.  Not measured on this card.
# rc 0 = controls valid and every run finished; 1 otherwise; 2 guard.  Arm verdicts are in $QRES/inkq8kl-report.txt, NOT in the rc.  Last line INKQ8KL_DONE rc=N; rc file $RES/inkq8kl.rc.
# ESTIMATE (not measured): ref dump ~8 min if not reused (32K prefill ~21 s + 512 single-token steps + load), then per run (stockbin, stock2, up to 4 arms) ~1.5 min => 10-20 min.  Box job, NOT RUN.
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/q8t/ink_q8t_common.sh
L=${INK_Q8T_KL_LEN:-32768}; TAIL=${INK_Q8T_KL_TAIL:-512}; STRIDE=${INK_Q8T_KL_STRIDE:-4}
IDS=$RES/inkcmb/ids/ids-$L.txt
KD=$QRES/kl; REP=$QRES/inkq8kl-report.txt
finish() { echo "INKQ8KL_DONE rc=$1"; echo "$1" > "$RES/inkq8kl.rc"; exit "$1"; }
q8_guard || finish 2
[ -s "$IDS" ] || { say "ERROR: $IDS missing (stage inkcmbids of the inkcmb package wrote it)"; finish 2; }
for _w in INK_KLD_TAIL INK_DUMP_CHUNK_TAIL INK_KLD_CHUNK_TAIL; do grep -q -a -F "$_w" "$BIN" || { say "ERROR: $BIN lacks $_w"; finish 2; }; done
mkdir -p "$KD"; : > "$REP"
GARMS=${INK_Q8T_KL_ARMS:-}
if [ -z "$GARMS" ]; then GARMS=$(sed -n 's/^KL_ARMS=//p' "$QRES/screen-report.txt" 2>/dev/null | tail -1); fi
if [ -z "$(echo $GARMS)" ]; then echo "no arm gained decode speed in stage inkq8screen (or no screen report): nothing to score (INK_Q8T_KL_ARMS=\"q8trunk ...\" scores arms anyway)" | tee -a "$REP"; finish 0; fi
tr -d '\r\n' < "$IDS" > "$KD/ids-$L.nonl"
[ -s "$KD/ids-$L.nonl" ] || { say "ERROR: empty ids copy"; finish 2; }
T="timeout -k 60"
rc=0
rep() { echo "$*" | tee -a "$REP"; }
fnum() { grep -a -o "$2=[-+0-9.eE]*" "$1" | tail -1 | cut -d= -f2; }
fle() { awk -v a="$1" -v b="$2" 'BEGIN { exit !(a + 0 <= b + 0) }'; }
fabs() { awk -v a="$1" 'BEGIN { if (a < 0) a = -a; printf "%.8f", a }'; }
fsub() { awk -v a="$1" -v b="$2" 'BEGIN { printf "%.8f", a - b }'; }
exe_of() { case "$1" in stockbin) echo "$STOCK_BIN";; *) echo "$BIN";; esac; }
MC=$(MAXC_FOR "$L"); ref=$KD/ref-L$L.bin
rep "== token-forcing KL at L=$L (ref from $(basename "$STOCK_BIN"); tail $TAIL stride $STRIDE; chunk 1 on the scored region); arms: $GARMS"
OLDREF=""
for _c in "$RES/inkfast/kl/ref-L$L.bin" "$RES/inkcmb/klgate/ref-L$L.bin"; do [ -s "$_c" ] && { OLDREF=$_c; break; }; done
if [ -s "$ref" ]; then say "ref already there: $ref"
elif [ "${INK_Q8T_REF_REUSE:-1}" = 1 ] && [ -n "$OLDREF" ]; then cp -p "$OLDREF" "$ref.part" && mv "$ref.part" "$ref" && say "ref reused from $OLDREF" && rep "ref reused from $OLDREF (same stock binary and ids)"
else
  say "DUMP ref L=$L"
  env INK_KLD_TAIL="$TAIL" INK_KLD_STRIDE="$STRIDE" INK_DUMP_CHUNK_TAIL=1 $T 3000 "$STOCK_BIN" --native "$MODEL" --max-context "$MC" --vram-experts-gb "$VRAM_EXPERTS_GIB" --draft off \
    --dump-ref "$ref.part" --prompt-ids "@$KD/ids-$L.nonl" > "$KD/ref.out" 2> "$KD/ref.err"
  r=$?
  if [ $r -ne 0 ] || ! grep -q '^\[dump-ref\] wrote' "$KD/ref.out"; then rep "REF FAILED rc=$r: $(tail -2 "$KD/ref.err" | tr '\n' ' ' | cut -c1-200)"; rm -f "$ref.part"; finish 1; fi
  mv "$ref.part" "$ref"
fi
fl_kld=""; fl_top=""; fl_dnll=""
for arm in stockbin stock2 $GARMS; do
  q8t_arm_def "$arm" || { say "unknown arm $arm"; rc=1; continue; }
  say "KL arm=$arm L=$L env [$AENV]"
  env $AENV INK_KLD_CHUNK_TAIL=1 $T 3000 "$(exe_of "$arm")" --native "$MODEL" --max-context "$MC" --vram-experts-gb "$VRAM_EXPERTS_GIB" --draft off --kld-eval "$ref" \
    > "$KD/$arm.out" 2> "$KD/$arm.err"
  r=$?
  kld=$(fnum "$KD/$arm.out" "Mean KLD"); top=$(fnum "$KD/$arm.out" "Top-1"); dn=$(fnum "$KD/$arm.out" "dNLL")
  if [ $r -ne 0 ] || [ -z "$kld" ]; then rep "KL arm=$arm FAILED rc=$r: $(tail -2 "$KD/$arm.err" | tr '\n' ' ' | cut -c1-200)"; rc=1; continue; fi
  miss=$(proofs_missing "$AGREPL" "$KD/$arm.err")
  case "$arm" in
    stockbin|stock2)
      if [ -z "$fl_kld" ] || ! fle "$kld" "$fl_kld"; then fl_kld=$kld; fi
      [ -n "$fl_top" ] || fl_top=$top; [ -n "$fl_dnll" ] || fl_dnll=$dn
      cls=CONTROL
      fle "$kld" 0.0000001 || { rep "CONTROL $arm KLD $kld is not 0: the engine is not run-to-run exact here, read every arm against this floor"; rc=1; };;
    *)
      [ -n "$fl_kld" ] || fl_kld=0
      over=$(awk -v k="$kld" -v f="$fl_kld" 'BEGIN { printf "%.8f", k - f }')
      if grep -a -q "unembedding left unchanged" "$KD/$arm.err" && [ "$arm" = q8unembed ]; then
        if fle "$over" 0.0000001; then cls=NOOP; else cls="NOOP-BUT-KLD-MOVED"; rc=1; fi
      elif fle "$over" 0.001; then cls=LOW
      elif fle "$over" 0.01; then cls=MID
      else cls=HIGH; fi;;
  esac
  [ -z "$miss" ] || { cls="$cls+INERT"; rc=1; }
  dt=$(fabs "$(fsub "${top:-0}" "${fl_top:-0}")"); dd=$(fsub "${dn:-0}" "${fl_dnll:-0}")
  rep "KL arm=$arm L=$L meanKLD=$kld top1=$top% dNLL=$dn floorKLD=${fl_kld:-n/a} d_top1=$dt d_dNLL=$dd class=$cls proofs=$([ -z "$miss" ] && echo yes || echo "MISSING $miss")"
done
rep "compare (MEASURED earlier, inkcmbkl, same ids/ref): bundle gfx11fast 2.35e-3 / 96.88% / -0.0114; gqa 4.44e-4 / 97.66% / +0.0045; dec16 3.93e-4 / 99.22% / +0.0012.  THIRD-PARTY (Strix Halo verify width): Q8_G32 trunk 0.007 prose / 0.006 code"
say "report: $REP"
finish $rc
