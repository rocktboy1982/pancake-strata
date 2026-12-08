#!/bin/sh
# ink_all_parity.sh (stage inkallparity): parity of the merged Inkling switches against the shipped path, on the downloaded SQ-10 (INK_MODEL=SQ-15 for the other pack).
# PART A, BIT-EXACT arms (STRATA_INK_DEC_FUSE only): arms INK_ALL_EXACT, default "0 0 1 2 4 8 16 32 31 63 3 12 24 36 15": the base twice (a base that differs from itself makes the whole stage
# inconclusive), every exact bit alone, 31, 63 and the exact combinations 3 (1+2), 12 (4+8), 24 (8+16), 36 (4+32), 15 (1+2+4+8).  Two probes per arm, both with STRATA_INK_HASH=1 (one [HASH] line per
# forward step: order independent 64-bit hashes of cur / mlpin / router logits at EVERY visit, and of q, the K/V ShortConv outputs, the attention output and the sinks at visit 0):
#   cli: 64-token GREEDY generation from the engine's built-in 10-token prompt     ctx: --bench, synthetic 3000-token prompt, 24 decode steps (the split boundaries and the merge order matter there)
# Verdict per arm: tokens (stdout) identical to base, [HASH] lines identical (md5; first differing line printed), the proof line present, the startup line 'combination: bit-exact ... = yes' present.
# PART B, NOT bit-exact arms (GQA_SHARED reorders a sum, KV_INT8 quantises the KV, VERIFY_ECAP drops experts): INK_ALL_AGREE, default "gqa best int8 lossy": no hash comparison (it must differ):
#   the 64-token greedy text of cli is compared with the base text: common-prefix length in characters and as a percentage of the base text, the run must finish rc 0 with the proof line and
#   'combination: bit-exact against the stock build = NO'.  A divergence inside the first 20 tokens (about 80 characters) is flagged SUSPECT (rounding of a reordered sum does not flip early tokens
#   at temperature 0); int8 may diverge earlier and is only reported.  The decision for these switches is the Inkling gate plan (greedy agreement over 24 prompts against the stock-vs-stock floor,
#   the 18-task gate): script ink_all_gate.sh (NOT a queued stage), and the VERIFY_ECAP / DFlash 2 verify path is only exercised there (DFlash 2 needs the HTTP server).
# Output: $RES/inkall-parity-<model>/ (per arm logs), $RES/inkall-parity-<model>.txt (verdict table).  Last line: INKALLPARITY_DONE rc=N  (0 = part A identical and live, part B live and not suspect,
# 1 = a difference, an inert arm or a suspect divergence, 2 = setup problem).   Box job, NOT RUN (PC session 2026-12-03).  Modelled on ink_r2_parity.sh.
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/chain2/ink_chain_common.sh
. $IKC/ink_chain_arms.sh
EXACT=${INK_ALL_EXACT:-"0 0 1 2 4 8 16 32 31 63 3 12 24 36 15"}
AGREE=${INK_ALL_AGREE:-"gqa best int8 lossy"}
CTXLEN=${INK_ALL_CTX:-3000}
LOGD=$RES/inkall-parity-$INK_MODEL; OUTF=$RES/inkall-parity-$INK_MODEL.txt
pack_where
finish() { echo "INKALLPARITY_DONE rc=$1"; echo "$1" > "$RES/inkallparity.rc"; exit "$1"; }
[ -x "$BIN" ] || { say "ERROR: $BIN missing"; finish 2; }
[ -f "$MODEL.ok" ] || { say "ERROR: pack not verified (stage inkdl)"; finish 2; }
[ "$(cat "$RES/inkbuildall.rc" 2>/dev/null)" = 0 ] || { say "ERROR: stage inkallmake has not passed"; finish 2; }
grep -q -F "combination: bit-exact against the stock build = " "$BIN" || { say "ERROR: $BIN has no ink-all code (stage inkbuildall)"; finish 2; }
mkdir -p "$LOGD"; : > "$OUTF"
T="timeout -k 30"
run_cli() { # $1 env words $2 tag
  env $1 STRATA_INK_HASH=1 $T 900 "$BIN" --native "$MODEL" --max-context 8192 --vram-experts-gb "$VRAM_EXPERTS_GIB" --draft off --gen 64 --temp 0 \
    > "$LOGD/$2.cli.out" 2> "$LOGD/$2.cli.err"
  echo "$?" > "$LOGD/$2.cli.rc"
}
run_ctx() {
  env $1 STRATA_INK_HASH=1 $T 1500 "$BIN" --bench --native "$MODEL" --max-context 8192 --vram-experts-gb "$VRAM_EXPERTS_GIB" --draft off --prompt-len "$CTXLEN" --gen 24 \
    > "$LOGD/$2.ctx.out" 2> "$LOGD/$2.ctx.err"
  echo "$?" > "$LOGD/$2.ctx.rc"
}
hashes() { grep '^\[HASH\]' "$1" > "$1.hash"; md5sum < "$1.hash" | cut -c1-32; }
idx=0; base_cli=""; base_ctx=""; base_tk=""; first_tag=""; first=""; firstx=""; rc=0; inconclusive=0
say "PART A: exact arms [$EXACT]"
for b in $EXACT; do
  idx=$((idx + 1)); tag=f$b-$idx
  arm_def "f$b" || { say "bad arm f$b"; rc=1; continue; }
  say "RUN arm bits=$b ($tag) env [$AENV]"
  run_cli "$AENV" "$tag"; run_ctx "$AENV" "$tag"
  for p in cli ctx; do
    r=$(cat "$LOGD/$tag.$p.rc"); [ "$r" = 0 ] || { say "  $p rc=$r: $(tail -2 "$LOGD/$tag.$p.err" | tr '\n' ' ' | cut -c1-240)"; rc=1; }
  done
  hc=$(hashes "$LOGD/$tag.cli.err"); hx=$(hashes "$LOGD/$tag.ctx.err")
  nc=$(wc -l < "$LOGD/$tag.cli.err.hash"); nx=$(wc -l < "$LOGD/$tag.ctx.err.hash")
  tk=$(md5sum < "$LOGD/$tag.cli.out" | cut -c1-32)
  proof=skip; comb=skip
  if [ "$b" != 0 ]; then
    grep -q -F "$AGREP" "$LOGD/$tag.cli.err" && proof=yes || proof=NO
    grep -q -F "combination: bit-exact against the stock build = yes" "$LOGD/$tag.cli.err" && comb=yes || comb=NO
  fi
  if [ "$idx" = 1 ]; then base_cli=$hc; base_ctx=$hx; base_tk=$tk; first_tag=$tag; verdict="BASE (hash lines cli=$nc ctx=$nx)"
  else
    vt=same; vc=same; vx=same
    [ "$tk" = "$base_tk" ] || vt=DIFF
    [ "$hc" = "$base_cli" ] || { vc=DIFF; first=$(diff "$LOGD/$first_tag.cli.err.hash" "$LOGD/$tag.cli.err.hash" | head -1); }
    [ "$hx" = "$base_ctx" ] || { vx=DIFF; firstx=$(diff "$LOGD/$first_tag.ctx.err.hash" "$LOGD/$tag.ctx.err.hash" | head -1); }
    verdict="tokens=$vt hash_cli=$vc hash_ctx=$vx proof=$proof combination_line=$comb hash_lines cli=$nc ctx=$nx"
    if [ "$b" = 0 ]; then
      [ "$vt" = same ] && [ "$vc" = same ] && [ "$vx" = same ] || { inconclusive=1; verdict="$verdict  BASE-NOT-REPRODUCIBLE"; }
    else
      [ "$vt" = same ] && [ "$vc" = same ] && [ "$vx" = same ] && [ "$proof" = yes ] && [ "$comb" = yes ] || rc=1
      [ "$vc" = DIFF ] && verdict="$verdict first_cli_diff: $(echo "$first" | cut -c1-120)"
      [ "$vx" = DIFF ] && verdict="$verdict first_ctx_diff: $(echo "$firstx" | cut -c1-120)"
    fi
  fi
  [ "$nc" -ge 60 ] && [ "$nx" -ge 20 ] || { verdict="$verdict  TOO-FEW-HASH-LINES"; rc=1; }
  echo "PARITY bits=$b $verdict" | tee -a "$OUTF"
  sleep 3
done
[ $inconclusive = 1 ] && { say "INCONCLUSIVE: the base differs from itself"; rc=1; }
say "PART A2: the shipped binary $STOCK_BIN (no switches exist) against the ink-all binary with every switch off: greedy tokens must be identical"
env $T 900 "$STOCK_BIN" --native "$MODEL" --max-context 8192 --vram-experts-gb "$VRAM_EXPERTS_GIB" --draft off --gen 64 --temp 0 > "$LOGD/stockbin.cli.out" 2> "$LOGD/stockbin.cli.err"; echo "$?" > "$LOGD/stockbin.cli.rc"
stk=$(md5sum < "$LOGD/stockbin.cli.out" | cut -c1-32)
if [ "$(cat "$LOGD/stockbin.cli.rc")" = 0 ] && [ "$stk" = "$base_tk" ]; then echo "STOCKBIN-vs-ALLBIN-OFF tokens=same" | tee -a "$OUTF"; else echo "STOCKBIN-vs-ALLBIN-OFF tokens=DIFF (stock rc=$(cat "$LOGD/stockbin.cli.rc"); the off state of the new build is NOT the shipped behaviour: stop and read the logs)" | tee -a "$OUTF"; rc=1; fi
say "PART B: not bit-exact arms [$AGREE] (greedy agreement with the base text $first_tag)"
base_out=$LOGD/$first_tag.cli.out
base_len=$(wc -c < "$base_out")
for a in $AGREE; do
  arm_def "$a" || { say "unknown arm $a"; rc=1; continue; }
  tag=$a
  say "RUN arm $a env [$AENV]"
  run_cli "$AENV" "$tag"; run_ctx "$AENV" "$tag"
  for p in cli ctx; do
    r=$(cat "$LOGD/$tag.$p.rc"); [ "$r" = 0 ] || { say "  $p rc=$r: $(tail -2 "$LOGD/$tag.$p.err" | tr '\n' ' ' | cut -c1-240)"; rc=1; }
  done
  proof=NO; grep -q -F "$AGREP" "$LOGD/$tag.cli.err" && proof=yes
  comb=NO; grep -q -F "combination: bit-exact against the stock build = NO" "$LOGD/$tag.cli.err" && comb=yes
  cmpb=$(cmp -l "$base_out" "$LOGD/$tag.cli.out" 2>/dev/null | head -1 | awk '{print $1}')   # first differing byte (1-based); empty = no difference in the common part
  this_len=$(wc -c < "$LOGD/$tag.cli.out")
  if [ -z "$cmpb" ]; then pre=$base_len; [ "$this_len" -lt "$pre" ] && pre=$this_len; else pre=$((cmpb - 1)); fi
  pct=0; [ "$base_len" -gt 0 ] && pct=$((100 * pre / base_len))
  flag=""
  [ "$proof" = yes ] && [ "$comb" = yes ] || { flag="$flag INERT-OR-NO-COMBINATION-LINE"; rc=1; }
  if [ "$a" != int8 ] && [ "$a" != lossy ] && [ "$pre" -lt 80 ]; then flag="$flag SUSPECT(prefix under 80 characters)"; rc=1; fi
  grep -q -E "NaN|[Hh]ip error|hipError" "$LOGD/$tag.cli.err" && { flag="$flag ERROR-IN-LOG"; rc=1; }
  echo "AGREE arm=$a proof=$proof combination_line=$comb common_prefix_chars=$pre of $base_len ($pct%) $flag" | tee -a "$OUTF"
  sleep 3
done
say "verdict table: $OUTF   (next: the Inkling gate plan, ink_all_gate.sh, for every not bit-exact arm)"
finish $rc
