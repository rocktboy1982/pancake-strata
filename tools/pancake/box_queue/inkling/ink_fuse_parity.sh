#!/bin/sh
# ink_fuse_parity.sh (stage inkfuseparity): BIT-EXACT parity of STRATA_INK_DEC_FUSE against the shipped path, on the downloaded SQ-10 (INK_MODEL=SQ-15 for the other pack).
# The switch is a bit set (1 QKV gemv, 2 ShortConv K/V in the KV-store kernel, 4 attention part+reduce, 8 router gemv+top-8, 16 pre-MLP mix in the router); the arms are
#   f0 (0, the base, run TWICE: a base that differs from itself makes the whole stage inconclusive), f1 f2 f4 f8 f16, and f31 (all bits).  INK_FUSE_ARMS overrides the list of bit values.
# Two probes per arm, both with STRATA_INK_HASH=1 (the engine prints a [HASH] line per forward step: order independent 64-bit hashes of cur / mlpin / router logits at EVERY visit,
# and of q, the K/V ShortConv outputs, the attention output and the sinks at visit 0 -> any single flipped bit shows up):
#   cli    : 64-token GREEDY generation from the engine's built-in 10-token prompt (global visits at positions < 100)
#   ctx    : --bench with a synthetic 3000-token prompt and 24 decode steps (the global attention walks ~3000 keys in 4 splits: the split boundaries and the merge order matter there)
# Verdict per arm and probe: tokens (stdout of cli) identical to base, [HASH] lines identical to base (md5 of the lines; the first differing line is printed), the proof line of the arm present
# in the log (an arm without its proof line did not run its switch: INERT, not a pass).  The decode graph is used in every arm (not STRATA_HIP_PROF).
# Output: $RES/inkfuse-parity-<model>/ (per arm logs), $RES/inkfuse-parity-<model>.txt (the verdict table).  Last line: INKFUSEPARITY_DONE rc=N  (0 = every arm identical and live, 1 = a difference or an inert arm, 2 = setup problem).
# Box job, NOT RUN (PC session 2026-12-03).  Modelled on ink_selfcheck.sh.
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/ink_common.sh
ARMS=${INK_FUSE_ARMS:-"0 0 1 2 4 8 16 31"}
CTXLEN=${INK_FUSE_CTX:-3000}
LOGD=$RES/inkfuse-parity-$INK_MODEL; OUTF=$RES/inkfuse-parity-$INK_MODEL.txt
finish() { echo "INKFUSEPARITY_DONE rc=$1"; echo "$1" > "$RES/inkfuseparity.rc"; exit "$1"; }
[ -x "$BIN" ] || { say "ERROR: $BIN missing"; finish 2; }
[ -f "$MODEL.ok" ] || { say "ERROR: pack not verified (stage inkdl)"; finish 2; }
grep -q "STRATA_INK_DEC_FUSE=%u: exact decode fusions on" "$BIN" || { say "ERROR: $BIN has no ink-fuse code (stage inkfusemake)"; finish 2; }
mkdir -p "$LOGD"; : > "$OUTF"
T="timeout -k 30"
run_cli() { # $1 bits $2 tag
  env STRATA_INK_DEC_FUSE="$1" STRATA_INK_HASH=1 $T 900 "$BIN" --native "$MODEL" --max-context 8192 --vram-experts-gb "$VRAM_EXPERTS_GIB" --draft off --gen 64 --temp 0 \
    > "$LOGD/$2.cli.out" 2> "$LOGD/$2.cli.err"
  echo "$?" > "$LOGD/$2.cli.rc"
}
run_ctx() {
  env STRATA_INK_DEC_FUSE="$1" STRATA_INK_HASH=1 $T 1500 "$BIN" --bench --native "$MODEL" --max-context 8192 --vram-experts-gb "$VRAM_EXPERTS_GIB" --draft off --prompt-len "$CTXLEN" --gen 24 \
    > "$LOGD/$2.ctx.out" 2> "$LOGD/$2.ctx.err"
  echo "$?" > "$LOGD/$2.ctx.rc"
}
hashes() { grep '^\[HASH\]' "$1" > "$1.hash"; md5sum < "$1.hash" | cut -c1-32; }
n=0; base_cli=""; base_ctx=""; rc=0; inconclusive=0
for b in $ARMS; do
  n=$((n + 1)); tag=f$b-$n
  say "RUN arm bits=$b ($tag)"
  run_cli "$b" "$tag"; run_ctx "$b" "$tag"
  for p in cli ctx; do
    r=$(cat "$LOGD/$tag.$p.rc"); [ "$r" = 0 ] || { say "  $p rc=$r: $(tail -2 "$LOGD/$tag.$p.err" | tr '\n' ' ' | cut -c1-240)"; rc=1; }
  done
  hc=$(hashes "$LOGD/$tag.cli.err"); hx=$(hashes "$LOGD/$tag.ctx.err")
  nc=$(wc -l < "$LOGD/$tag.cli.err.hash"); nx=$(wc -l < "$LOGD/$tag.ctx.err.hash")
  tk=$(md5sum < "$LOGD/$tag.cli.out" | cut -c1-32)
  proof=skip; [ "$b" != 0 ] && { grep -q "STRATA_INK_DEC_FUSE=$b: exact decode fusions on" "$LOGD/$tag.cli.err" && proof=yes || proof=NO; }
  if [ "$n" = 1 ]; then base_cli=$hc; base_ctx=$hx; base_tk=$tk; verdict="BASE (hash lines cli=$nc ctx=$nx)"
  else
    vt=same; vc=same; vx=same
    [ "$tk" = "$base_tk" ] || vt=DIFF
    [ "$hc" = "$base_cli" ] || { vc=DIFF; first=$(diff "$LOGD/f0-1.cli.err.hash" "$LOGD/$tag.cli.err.hash" | head -1); }
    [ "$hx" = "$base_ctx" ] || { vx=DIFF; firstx=$(diff "$LOGD/f0-1.ctx.err.hash" "$LOGD/$tag.ctx.err.hash" | head -1); }
    verdict="tokens=$vt hash_cli=$vc hash_ctx=$vx proof=$proof hash_lines cli=$nc ctx=$nx"
    if [ "$b" = 0 ]; then
      # the second base run: any difference means the engine is not deterministic here, so no arm can be judged
      [ "$vt" = same ] && [ "$vc" = same ] && [ "$vx" = same ] || { inconclusive=1; verdict="$verdict  BASE-NOT-REPRODUCIBLE"; }
    else
      [ "$vt" = same ] && [ "$vc" = same ] && [ "$vx" = same ] && [ "$proof" = yes ] || rc=1
      [ "$vc" = DIFF ] && verdict="$verdict first_cli_diff: $(echo "$first" | cut -c1-120)"
      [ "$vx" = DIFF ] && verdict="$verdict first_ctx_diff: $(echo "$firstx" | cut -c1-120)"
    fi
  fi
  [ "$nc" -ge 60 ] && [ "$nx" -ge 20 ] || { verdict="$verdict  TOO-FEW-HASH-LINES"; rc=1; }
  echo "PARITY bits=$b $verdict" | tee -a "$OUTF"
  sleep 3
done
[ $inconclusive = 1 ] && { say "INCONCLUSIVE: the base differs from itself"; rc=1; }
say "verdict table: $OUTF"
finish $rc
