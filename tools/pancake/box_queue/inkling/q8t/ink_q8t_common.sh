# ink_q8t_common.sh - sourced by the stage scripts of the Inkling Q8 trunk / Q8 unembedding package (stages inkq8*).  NOT RUN until installed (PC session 2026-12-04).
# The engine of this package is bin/ink-q8.bin (branch tx-inkq8, built by stage inkq8build); the chain common file takes BIN from INK_BIN, so BIN = ink-q8.bin here.
# Sources the combination package's common file (ink_cmb_common.sh: D IK RES OUT MODEL VISION DF2 TOK PYV WT VRAM_EXPERTS_GIB say free_bytes MAXC_FOR STOCK_SHA, cmb_guard_common) and adds
#   IKQ  = $IK/q8t (these scripts)    QRES = $RES/inkq8 (EVERY result of the package lives here; nothing of inkcmb / inkfast paths is written, the inkcmb ids and ref files are only READ).
D0=/home/dan/clone-of-d/pancake-box/leads-test
INK_BIN=$D0/bin/ink-q8.bin; export INK_BIN
. $D0/inkling/cmb/ink_cmb_common.sh
IKQ=$IK/q8t
QRES=$RES/inkq8
mkdir -p "$QRES"
. $IKQ/ink_q8t_arms.sh
# q8_guard: returns 1 (after saying why) when a stage must not touch the GPU
q8_guard() {
  cmb_guard_common || return 1
  _want=$(cut -d' ' -f1 "$RES/ink_q8t_bin.sha256" 2>/dev/null); _have=$(sha256sum "$BIN" | cut -d' ' -f1)
  [ -n "$_want" ] && [ "$_want" = "$_have" ] || { say "ERROR: sha256 of $BIN ($_have) is not the one recorded by inkq8build ($_want)"; return 1; }
  grep -q -a -F "STRATA_INK_Q8_TRUNK=1 (LOSSY" "$BIN" || { say "ERROR: $BIN has no STRATA_INK_Q8_TRUNK code (wrong binary)"; return 1; }
  return 0
}
