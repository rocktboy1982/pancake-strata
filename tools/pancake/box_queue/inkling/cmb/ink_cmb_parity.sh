#!/bin/sh
# ink_cmb_parity.sh (stage inkcmbparity): CTX-HASH + TOKEN parity of the combination arms against stock; native engine, drafting off, SQ-10 pack.
# WHAT CHANGED against chain2/ink_chain_parity.sh (read of inkparityall2, state log 2026-12-04 03:30): the CLI [HASH] lines are not reproducible even stock vs stock, so the CLI hash criterion is DROPPED.
# Valid criteria: (1) TOKENS: the 64-token greedy answer of the engine's own --tail-gen mode (chunked 2048 prefill + greedy decode, ONE process per arm for all lengths) after a real-text prompt of L ids
# (ids-L.txt, nested prefixes of one corpus text; stage inkcmbids);  (2) the CTX hash = md5 of the [HASH] lines of `--bench --prompt-len L --gen 24` with STRATA_INK_HASH=1 (hidden-state hashes at every visit).
# CONTROL FIRST: stock and stock2 (same build, no switch).  If stock2 differs from stock in tokens at a length, every verdict at that length is INVALID; if only the ctx hash differs, the ctx verdicts at that
# length are INVALID (tokens still judged).  Lengths INK_CMB_CTXS (default "3000 12000 32768"): DEC_SPLITS acts from position 8192, so at 3000 an arm that only sets DEC_SPLITS is INACTIVE (reported
# as inactive, never as exact); 12000 and 32768 make it act.  Arms INK_CMB_PARITY_ARMS (default "gqa dec16 gfx11fast f31 all4"; env names in ink_cmb_arms.sh).
# Lines:  PARITY arm= L= tokens=same|DIFF ctx_hash=same|DIFF proofs= combo_line= dec_splits_inactive= ...     CLASS arm= ctx_exact=yes|no|invalid|inactive tokens=same|DIFF@L expected=exact|notexact
#   ctx_exact=yes = ctx hash identical at every active length AND tokens identical (bit-exact on the ctx path by hash);  tokens=same ctx_exact=no = tokens equal, hidden states differ (reordering: the KL gate
#   decides);  tokens=DIFF = the greedy answer left stock (first differing token printed).
# NOTE 'combination: bit-exact ... = yes' of the engine only knows DEC_FUSE bits, DEC_SPLITS, GQA, KV_INT8, ECAP (it prints yes for gfx11fast although the GFX11 line says the fused SWA prefill attention is not
# bit-exact): recorded as combo_line=, never a criterion.
# rc 0 = controls reproducible, every proof present, no run failed, f31 (the exact arm) exact on the ctx path;  1 = otherwise;  2 = guard.  Other arms being NOT exact is a RESULT, not an rc.
# Output: $CRES/parity/ (logs, answers), $CRES/parity-SQ-10.txt (table), $CRES/parity-classes.txt.  Last line INKCMBPARITY_DONE rc=N.
# ESTIMATE (not measured; inkparityall2: ~6 s per short run, prefill 1500-1900 tok/s): per arm 1 tail-gen process (~48k prompt tokens: ~40 s) + 3 bench runs (~10-45 s) => 7 arms ~15-20 min.  Box job, NOT RUN.
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/cmb/ink_cmb_common.sh
ARMS=${INK_CMB_PARITY_ARMS:-"gqa dec16 gfx11fast f31 all4"}
CTXS=${INK_CMB_CTXS:-"3000 12000 32768"}
CMB_NEED_LENS=$CTXS
LOGD=$CRES/parity; OUTF=$CRES/parity-$INK_MODEL.txt; CLASSF=$CRES/parity-classes.txt; RT=$LOGD/results.tmp
finish() { echo "INKCMBPARITY_DONE rc=$1"; echo "$1" > "$CRES/inkcmbparity.rc"; exit "$1"; }
cmb_guard_common needids || finish 2
mkdir -p "$LOGD"; : > "$OUTF"; : > "$CLASSF"; : > "$RT"
T="timeout -k 30"
rc=0
MAXL=$(max_of "$CTXS")
make_tsv "$CTXS" "$LOGD/prompts.tsv" 64
run_tg() { # $1 env words, $2 arm tag: one process, every length
  env $1 $T 3000 "$BIN" --native "$MODEL" --max-context "$(MAXC_FOR "$MAXL")" --vram-experts-gb "$VRAM_EXPERTS_GIB" --draft off --tail-gen "$LOGD/prompts.tsv" --tail-gen-out "$LOGD/$2.tg.tsv" \
    > "$LOGD/$2.tg.out" 2> "$LOGD/$2.tg.err"
  echo "$?" > "$LOGD/$2.tg.rc"
  split_answers "$LOGD/$2.tg.tsv" "$LOGD/ans.$2" 2>/dev/null
}
run_ctx() { # $1 env words, $2 tag, $3 L
  env $1 STRATA_INK_HASH=1 $T 1500 "$BIN" --bench --native "$MODEL" --max-context "$(MAXC_FOR "$3")" --vram-experts-gb "$VRAM_EXPERTS_GIB" --draft off --prompt-len "$3" --gen 24 \
    > "$LOGD/$2.L$3.ctx.out" 2> "$LOGD/$2.L$3.ctx.err"
  echo "$?" > "$LOGD/$2.L$3.ctx.rc"
}
hashes() { grep '^\[HASH\]' "$1" > "$1.hash"; md5sum < "$1.hash" | cut -c1-32; }
# do_arm ARM : runs the tail-gen process and the ctx probes of one arm; sets A_OK (0 ok), A_MISS (missing proofs), A_COMB
do_arm() {
  A_OK=1; A_MISS=""; A_COMB=none
  cmb_arm_def "$1" || { say "unknown arm $1"; return 1; }
  say "RUN arm=$1 env [$AENV]"
  run_tg "$AENV" "$1"
  [ "$(cat "$LOGD/$1.tg.rc")" = 0 ] || { say "  tail-gen rc=$(cat "$LOGD/$1.tg.rc"): $(tail -2 "$LOGD/$1.tg.err" | tr '\n' ' ' | cut -c1-240)"; return 1; }
  for L in $CTXS; do
    run_ctx "$AENV" "$1" "$L"
    [ "$(cat "$LOGD/$1.L$L.ctx.rc")" = 0 ] || { say "  ctx L=$L rc=$(cat "$LOGD/$1.L$L.ctx.rc"): $(tail -2 "$LOGD/$1.L$L.ctx.err" | tr '\n' ' ' | cut -c1-240)"; return 1; }
    sleep 2
  done
  A_MISS=$(proofs_missing "$AGREPL" "$LOGD/$1.tg.err" "$LOGD/$1.L$MAXL.ctx.err")
  grep -q -F "combination: bit-exact against the stock build = yes" "$LOGD/$1.tg.err" && A_COMB=yes
  grep -q -F "combination: bit-exact against the stock build = NO" "$LOGD/$1.tg.err" && A_COMB=NO
  grep -q -E "NaN|[Hh]ip error|hipError" "$LOGD/$1.tg.err" "$LOGD/$1.L$MAXL.ctx.err" && { say "  ERROR-IN-LOG"; return 1; }
  A_OK=0
  return 0
}
say "controls + arms [$ARMS], lengths [$CTXS]; the CLI hash is not used"
do_arm stock || { say "stock failed: nothing to compare with"; finish 1; }
do_arm stock2 || { say "stock2 failed: no control"; finish 1; }
for L in $CTXS; do
  ct=same; cmp -s "$LOGD/ans.stock/L$L.ans" "$LOGD/ans.stock2/L$L.ans" || ct=DIFF
  cx=same; [ "$(hashes "$LOGD/stock.L$L.ctx.err")" = "$(hashes "$LOGD/stock2.L$L.ctx.err")" ] || cx=DIFF
  n=$(tr ',' '\n' < "$LOGD/ans.stock/L$L.ans" | grep -c .)
  echo "CONTROL L=$L stock2-vs-stock tokens=$ct ctx_hash=$cx answer_tokens=$n ctx_hash_lines=$(wc -l < "$LOGD/stock.L$L.ctx.err.hash" | tr -d ' ')" | tee -a "$OUTF"
  echo "$ct $cx" > "$LOGD/ctrl.$L"
  [ "$ct" = same ] || { say "CONTROL tokens differ at L=$L: every verdict at this length is INVALID"; rc=1; }
  [ "$cx" = same ] || say "NOTE: ctx hash not reproducible stock-vs-stock at L=$L: ctx-hash verdicts at this length are INVALID (tokens still judged)"
  [ "$n" -ge 60 ] || { say "stock answer at L=$L has only $n tokens"; rc=1; }
done
for arm in $ARMS; do
  if ! do_arm "$arm"; then echo "PARITY arm=$arm FAILED-RUN" | tee -a "$OUTF"; echo "$arm 0 FAILED" >> "$RT"; rc=1; continue; fi
  for L in $CTXS; do
    read -r ct cx < "$LOGD/ctrl.$L"
    inact=$(arm_dec_inactive_at "$AENV" "$L")
    vt=same; kd="-"
    [ -s "$LOGD/ans.$arm/L$L.ans" ] || { vt=MISSING; kd="no-answer-line"; }
    [ "$vt" = MISSING ] || cmp -s "$LOGD/ans.stock/L$L.ans" "$LOGD/ans.$arm/L$L.ans" || { vt=DIFF; kd=$(tokdiff "$LOGD/ans.stock/L$L.ans" "$LOGD/ans.$arm/L$L.ans" | awk '{print "first_diff_token=" $1 "_of_" $2}'); }
    vx=same
    if [ "$(hashes "$LOGD/$arm.L$L.ctx.err")" != "$(hashes "$LOGD/stock.L$L.ctx.err")" ]; then
      vx=DIFF; fx=$(diff "$LOGD/stock.L$L.ctx.err.hash" "$LOGD/$arm.L$L.ctx.err.hash" | head -1 | cut -c1-80); kd="$kd first_ctx_diff: $fx"
    fi
    nx=$(wc -l < "$LOGD/$arm.L$L.ctx.err.hash" | tr -d ' ')
    [ "$nx" -ge 20 ] || { kd="$kd TOO-FEW-CTX-HASH-LINES"; rc=1; }
    pr=yes; [ -z "$A_MISS" ] || { pr="MISSING $A_MISS"; rc=1; }
    echo "PARITY arm=$arm L=$L tokens=$vt ctx_hash=$vx proofs=$pr combo_line=$A_COMB dec_splits_inactive=$inact ctx_hash_lines=$nx control_tokens=$ct control_ctx=$cx $kd" | tee -a "$OUTF"
    echo "$arm $L $vt $vx $inact $ct $cx ${pr%% *}" >> "$RT"
  done
done
for arm in $ARMS; do
  cmb_arm_def "$arm" || continue
  tk=same; seen=0; bad=0; inv=0; anyd=0
  while read -r a l vt vx inact ct cc prf; do
    [ "$a" = "$arm" ] || continue
    if [ "$vt" = FAILED ] || [ "$vt" = MISSING ]; then bad=1; continue; fi
    [ "$ct" = same ] || { bad=1; continue; }
    [ "$vt" = same ] || [ "$tk" != same ] || tk="DIFF@L$l"
    [ "$inact" = yes ] && continue
    [ "$cc" = same ] || { inv=$((inv + 1)); continue; }
    seen=$((seen + 1))
    [ "$vx" = same ] || anyd=1
  done < "$RT"
  [ "$bad" = 0 ] || rc=1
  if [ "$bad" = 1 ]; then cx=invalid
  elif [ "$anyd" = 1 ]; then cx=no
  elif [ "$seen" = 0 ] && [ "$inv" = 0 ]; then cx=inactive
  elif [ "$seen" = 0 ]; then cx=invalid
  elif [ "$inv" -gt 0 ]; then cx=yes-partial
  else cx=yes
  fi
  echo "CLASS arm=$arm ctx_exact=$cx tokens=$tk active_lengths_judged=$seen invalid_lengths=$inv expected=$AEXPECT env=[$AENV]" | tee -a "$OUTF" >> "$CLASSF"
  if [ "$arm" = f31 ] && { [ "$cx" != yes ] || [ "$tk" != same ]; }; then say "f31 is the exact arm and is NOT exact on the ctx path: read the logs"; rc=1; fi
done
say "table: $OUTF   classes: $CLASSF"
finish $rc
