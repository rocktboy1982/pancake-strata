# ink_cmb_arms.sh - sourced by the ink-combination scripts AFTER chain2/ink_chain_arms.sh (arm_def).  Adds the arms of the combination program and a MULTI-proof list.
#   cmb_arm_def NAME  -> AENV (env words), AARGS (extra engine args), AGREPL (proof strings separated by '|': EVERY one must be in the engine log, else the arm is INERT),
#                        AGREP (the first proof, for scripts written against arm_def), AEXPECT (exact | notexact: what the header ink_hip_combo.h / the switch text says).
#   Names: stock stock2 stocklate stockbin (no switch);  gqa  dec16  gfx11fast  f31 (= DEC_FUSE=31)  gqa-dec16  gqa-dec16-f31  all4 (= gfx11fast + gqa + dec16 + fuse31);
#          anything else is passed to the chain2 arm_def (f<bits>, dec16-allctx, int8 ...), its single AGREP becoming the list.
# Proof strings were checked on 2026-12-04 against the REAL box binary bin/ink-all.bin (grep -F) and against real startup logs (inkall-parity-SQ-10/f31-9.cli.err, best.cli.err, inkhttpall-SQ-10-dflash2-gqa.engine.log).
# Env names come from engine/src/inkling2/hip/ink_hip_port1.h + ink_hip_combo.h of the ink-all tree (head a28e4c0e5): STRATA_INK_GQA_SHARED=1, STRATA_INK_DEC_SPLITS=16 (applies from position
# STRATA_INK_DEC_SPLITS_MIN_CTX, default 8192, global visits only), STRATA_INK_GFX11_FAST=1, STRATA_INK_DEC_FUSE=31.
CMB_P_GQA="STRATA_INK_GQA_SHARED=1: global-visit attention"
CMB_P_D16="STRATA_INK_DEC_SPLITS=16: decode attention"
CMB_P_G11="STRATA_INK_GFX11_FAST=1: Strix Halo fast set"
CMB_P_F31="STRATA_INK_DEC_FUSE=31: exact decode fusions on"
CMB_P_RGD="combination rule: STRATA_INK_GQA_SHARED=1 wins over STRATA_INK_DEC_SPLITS"
CMB_P_RGF="combination rule: STRATA_INK_GQA_SHARED=1 replaces the split-KV"
CMB_P_RDF="combination rule: STRATA_INK_DEC_SPLITS>4 wins over STRATA_INK_DEC_FUSE bit 4"
cmb_arm_def() {
  AENV=""; AARGS=""; AGREP=""; AGREPL=""; AEXPECT=notexact
  case "$1" in
    stock|stock2|stocklate|stockbin|stockbinlate) AEXPECT=exact;;
    gqa)        AENV="STRATA_INK_GQA_SHARED=1"; AGREPL="$CMB_P_GQA";;
    dec16)      AENV="STRATA_INK_DEC_SPLITS=16"; AGREPL="$CMB_P_D16";;
    gfx11fast)  AENV="STRATA_INK_GFX11_FAST=1"; AGREPL="$CMB_P_G11";;
    f31)        AENV="STRATA_INK_DEC_FUSE=31"; AGREPL="$CMB_P_F31"; AEXPECT=exact;;
    gqa-dec16)  AENV="STRATA_INK_GQA_SHARED=1 STRATA_INK_DEC_SPLITS=16"; AGREPL="$CMB_P_GQA|$CMB_P_D16|$CMB_P_RGD";;
    gqa-dec16-f31) AENV="STRATA_INK_GQA_SHARED=1 STRATA_INK_DEC_SPLITS=16 STRATA_INK_DEC_FUSE=31"; AGREPL="$CMB_P_GQA|$CMB_P_D16|$CMB_P_F31|$CMB_P_RGD|$CMB_P_RGF|$CMB_P_RDF";;
    all4)       AENV="STRATA_INK_GFX11_FAST=1 STRATA_INK_GQA_SHARED=1 STRATA_INK_DEC_SPLITS=16 STRATA_INK_DEC_FUSE=31"; AGREPL="$CMB_P_G11|$CMB_P_GQA|$CMB_P_D16|$CMB_P_F31|$CMB_P_RGD|$CMB_P_RGF|$CMB_P_RDF";;
    *) arm_def "$1" || return 1; AGREPL=$AGREP; AEXPECT=$([ "$AEXACT" = yes ] && echo exact || echo notexact); return 0;;
  esac
  AGREP=${AGREPL%%|*}
  return 0
}
# proofs_missing LIST FILE...  -> prints the proof strings (in [ ]) of the '|' list that are in none of the files; prints nothing when all are present (or the list is empty)
proofs_missing() {
  _pl=$1; shift
  printf '%s\n' "$_pl" | tr '|' '\n' | while IFS= read -r _p; do
    [ -n "$_p" ] || continue
    grep -q -F -- "$_p" "$@" 2>/dev/null || printf '[%s] ' "$_p"
  done
}
# arm_dec_inactive_at ENV LEN -> prints yes when the arm's ONLY switch is STRATA_INK_DEC_SPLITS (no MIN_CTX override, nothing else set) and the last position (LEN + 64) stays below 8192: the split decode attention
# is then not exercised at all (the arm is identical to stock by inactivity, not by exactness).  An arm with any other switch is never inactive.
arm_dec_inactive_at() {
  case "$1" in *STRATA_INK_DEC_SPLITS_MIN_CTX=*) echo no; return;; esac
  _rest=$(printf '%s' "$1" | tr ' ' '
' | grep -v -E '^(STRATA_INK_DEC_SPLITS=[0-9]+)?$' | head -1)
  [ -z "$_rest" ] || { echo no; return; }
  case "$1" in *STRATA_INK_DEC_SPLITS=*) [ $(( $2 + 64 )) -lt 8192 ] && echo yes || echo no;; *) echo no;; esac
}
