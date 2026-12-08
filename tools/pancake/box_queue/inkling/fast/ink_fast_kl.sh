#!/bin/sh
# ink_fast_kl.sh (stage inkfastkl) = STAGE 2: ONE token-forcing KL run at ONE length (default 32768) for the arms that gained prefill in stage inkfastscreen.  No other test (owner 2026-12-04).
# The engine's native --dump-ref / --kld-eval (ink_main.cpp), exactly as the klgate stage of the inkcmb package did it:
#   reference logits dumped ONCE with the STOCK binary (bin/stock-inkling.bin) over the real-text id prompt of L ids: prefill in 2048-chunks, then the LAST 512 positions ONE TOKEN AT A TIME
#   (INK_DUMP_CHUNK_TAIL=1), every 4th kept (128 rows x 200058 floats); each arm re-scores the same tokens with INK_KLD_CHUNK_TAIL=1 and prints Mean KLD / Top-1 / dNLL.
#   IDS FILES: passed WITHOUT the trailing newline (tr -d, copy $FRES/kl/ids-L.nonl): the engine's id-list parser fails on the final newline (the failure of the first inkcmb KL stage).
#   REF REUSE: if $RES/inkcmb/klgate/ref-L<L>.bin exists (same stock binary, same ids-L.txt of stage inkcmbids) it is copied instead of dumped again (saves ~8 min at 32768); INK_FAST_REF_REUSE=0 forces a new dump.
# Arms: controls stockbin, stock2 (floor: must be KLD 0), then INK_FAST_KL_ARMS (default: the KL_ARMS= line of $FRES/screen-report.txt, i.e. the arms that gained; if the screen found none the stage
# says so and exits 0 without a GPU run).  Env INK_FAST_KL_LEN (default 32768), INK_FAST_KL_TAIL (512), INK_FAST_KL_STRIDE (4).
# Class (PROPOSED, UNVERIFIED: no accuracy margin exists for Inkling; thresholds chosen from the measured inkcmbkl numbers: gqa 4.44e-4 at 32768, GFX11_FAST bundle 2.35e-3):
#   EXACT = KLD <= floor + 1e-7 and top-1 equal;  NEAR = KLD <= 7e-4 and |dNLL - floor dNLL| <= 0.002 (top-1 is REPORTED, not gated: one flip of 128 rows = 0.78 pt);  FAIL otherwise.
# The comparison numbers already MEASURED at 32768 (state log 23:55, inkcmbkl): gqa 4.44e-4 / 97.66% / +0.0045; dec16 3.93e-4 / 99.22%; gfx11fast bundle 2.35e-3 / 96.88% / -0.0114; f31 exact.
# rc 0 = controls valid and every run finished; 1 otherwise; 2 guard.  Arm verdicts are in $FRES/inkfastkl-report.txt, NOT in the rc.  Last line INKFASTKL_DONE rc=N; rc file $RES/inkfastkl.rc.
# ESTIMATE (not measured): ref dump ~8 min if not reused (32K prefill ~21 s + 512 single-token steps ~10-20 s + load), then per run (stockbin, stock2, up to 6 arms) ~1.5 min => 12-20 min.  Box job, NOT RUN.
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/fast/ink_fast_common.sh
L=${INK_FAST_KL_LEN:-32768}; TAIL=${INK_FAST_KL_TAIL:-512}; STRIDE=${INK_FAST_KL_STRIDE:-4}
IDS=$RES/inkcmb/ids/ids-$L.txt
KD=$FRES/kl; REP=$FRES/inkfastkl-report.txt
finish() { echo "INKFASTKL_DONE rc=$1"; echo "$1" > "$RES/inkfastkl.rc"; exit "$1"; }
ff_guard || finish 2
[ -s "$IDS" ] || { say "ERROR: $IDS missing (stage inkcmbids of the inkcmb package wrote it)"; finish 2; }
for _w in INK_KLD_TAIL INK_DUMP_CHUNK_TAIL INK_KLD_CHUNK_TAIL; do grep -q -a -F "$_w" "$BIN" || { say "ERROR: $BIN lacks $_w"; finish 2; }; done
mkdir -p "$KD"; : > "$REP"
GARMS=${INK_FAST_KL_ARMS:-}
if [ -z "$GARMS" ]; then GARMS=$(sed -n 's/^KL_ARMS=//p' "$FRES/screen-report.txt" 2>/dev/null | tail -1); fi
if [ -z "$GARMS" ]; then echo "no arm gained prefill in stage inkfastscreen (or no screen report): nothing to score" | tee -a "$REP"; finish 0; fi
tr -d '\r\n' < "$IDS" > "$KD/ids-$L.nonl"
[ -s "$KD/ids-$L.nonl" ] || { say "ERROR: empty ids copy"; finish 2; }
T="timeout -k 60"
rc=0
rep() { echo "$*" | tee -a "$REP"; }
fnum() { sed -n "s/.*$2=\\([-+0-9.eE]*\\).*/\\1/p" "$1" | tail -1; }
fle() { awk -v a="$1" -v b="$2" 'BEGIN { exit !(a + 0 <= b + 0) }'; }
fabs() { awk -v a="$1" 'BEGIN { if (a < 0) a = -a; printf "%.8f", a }'; }
fsub() { awk -v a="$1" -v b="$2" 'BEGIN { printf "%.8f", a - b }'; }
exe_of() { case "$1" in stockbin) echo "$STOCK_BIN";; *) echo "$BIN";; esac; }
MC=$(MAXC_FOR "$L"); ref=$KD/ref-L$L.bin
rep "== token-forcing KL at L=$L (ref from $(basename "$STOCK_BIN"); tail $TAIL stride $STRIDE; chunk 1 on the scored region); arms: $GARMS"
OLDREF=$RES/inkcmb/klgate/ref-L$L.bin
if [ -s "$ref" ]; then say "ref already there: $ref"
elif [ "${INK_FAST_REF_REUSE:-1}" = 1 ] && [ -s "$OLDREF" ]; then cp -p "$OLDREF" "$ref.part" && mv "$ref.part" "$ref" && say "ref reused from $OLDREF" && rep "ref reused from the inkcmb klgate stage (same stock binary and ids)"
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
  fast_arm_def "$arm" || { say "unknown arm $arm"; rc=1; continue; }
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
      lim=$(awk -v f="$fl_kld" 'BEGIN { printf "%.8f", f + 0.0000001 }')
      dt=$(fabs "$(fsub "$top" "$fl_top")"); dd=$(fabs "$(fsub "$dn" "$fl_dnll")")
      if fle "$kld" "$lim" && fle "$dt" 0.0001; then cls=EXACT
      elif fle "$kld" 0.0007 && fle "$dd" 0.002; then cls=NEAR
      else cls=FAIL; fi;;
  esac
  [ -z "$miss" ] || { cls="$cls+INERT"; rc=1; }
  rep "KL arm=$arm L=$L meanKLD=$kld top1=$top% dNLL=$dn floorKLD=${fl_kld:-n/a} class=$cls proofs=$([ -z "$miss" ] && echo yes || echo "MISSING $miss")"
done
rep "compare (MEASURED earlier, inkcmbkl, same ids/ref): bundle gfx11fast 2.35e-3 / 96.88% / -0.0114; gqa 4.44e-4 / 97.66% / +0.0045; dec16 3.93e-4 / 99.22% / +0.0012"
say "report: $REP"
finish $rc
