# ink_fast_arms.sh - sourced AFTER ink_fast_common.sh.  The arms of the GFX11_FAST decomposition.
#   fast_arm_def NAME -> AENV (env words), AGREPL (proof strings separated by '|': EVERY one must be in the engine log, else the arm is INERT), AEXPECT (class from the engine's own line).
# Env names: ink_hip_port1.h of branch tx-inkfast: STRATA_INK_FAST_{CHUNK,ATTN_SWA,ATTN_GLOBAL,LOOPCTRL,FLUSH}=1 (one part each); STRATA_INK_GFX11_FAST=1 = the five together (bundle);
# STRATA_INK_GFX11_CHUNK=N (rows per prefill step, default 2048) is read by the CHUNK bit and by the bundle.
# Proof lines (printed by the engine at start, "[ink-halo] STRATA_INK_FAST_<NAME>=1 (<class>): ..."): the prefix 'STRATA_INK_FAST_<NAME>=1 (' is the proof.  The bundle needs its own line AND all five.
# An arm whose proof is missing means the gfx11 gate refused ("ignored on GPU ...") or the switch is not in the binary: INERT, not judged.
FP_CHUNK="STRATA_INK_FAST_CHUNK=1 ("; FP_SWA="STRATA_INK_FAST_ATTN_SWA=1 ("; FP_GLB="STRATA_INK_FAST_ATTN_GLOBAL=1 ("; FP_CTL="STRATA_INK_FAST_LOOPCTRL=1 ("; FP_FLS="STRATA_INK_FAST_FLUSH=1 ("
FP_BUNDLE="STRATA_INK_GFX11_FAST=1: Strix Halo fast set"
fast_arm_def() {
  AENV=""; AGREPL=""; AEXPECT=notexact
  case "$1" in
    stock|stock2|stocklate|stockbin|stockbinlate) AEXPECT=exact;;
    chunk)   AENV="STRATA_INK_FAST_CHUNK=1";       AGREPL="$FP_CHUNK";;
    swa)     AENV="STRATA_INK_FAST_ATTN_SWA=1";    AGREPL="$FP_SWA";;
    glob)    AENV="STRATA_INK_FAST_ATTN_GLOBAL=1"; AGREPL="$FP_GLB";;
    ctrl)    AENV="STRATA_INK_FAST_LOOPCTRL=1";    AGREPL="$FP_CTL";;
    flush)   AENV="STRATA_INK_FAST_FLUSH=1";       AGREPL="$FP_FLS"; AEXPECT=exact;;
    bundle)  AENV="STRATA_INK_GFX11_FAST=1";       AGREPL="$FP_BUNDLE|$FP_CHUNK|$FP_SWA|$FP_GLB|$FP_CTL|$FP_FLS";;
    # follow-up combinations (not in the default screen; name them in INK_FAST_ARMS / INK_FAST_KL_ARMS)
    attn)    AENV="STRATA_INK_FAST_ATTN_SWA=1 STRATA_INK_FAST_ATTN_GLOBAL=1"; AGREPL="$FP_SWA|$FP_GLB";;
    attnchunk) AENV="STRATA_INK_FAST_ATTN_SWA=1 STRATA_INK_FAST_ATTN_GLOBAL=1 STRATA_INK_FAST_CHUNK=1"; AGREPL="$FP_SWA|$FP_GLB|$FP_CHUNK";;
    noctrl)  AENV="STRATA_INK_FAST_CHUNK=1 STRATA_INK_FAST_ATTN_SWA=1 STRATA_INK_FAST_ATTN_GLOBAL=1 STRATA_INK_FAST_FLUSH=1"; AGREPL="$FP_CHUNK|$FP_SWA|$FP_GLB|$FP_FLS";;
    nochunk) AENV="STRATA_INK_FAST_ATTN_SWA=1 STRATA_INK_FAST_ATTN_GLOBAL=1 STRATA_INK_FAST_LOOPCTRL=1 STRATA_INK_FAST_FLUSH=1"; AGREPL="$FP_SWA|$FP_GLB|$FP_CTL|$FP_FLS";;
    gqa-chunk) AENV="STRATA_INK_GQA_SHARED=1 STRATA_INK_FAST_CHUNK=1"; AGREPL="STRATA_INK_GQA_SHARED=1: global-visit attention|$FP_CHUNK";;
    *) return 1;;
  esac
  return 0
}
proofs_missing() {
  _pl=$1; shift
  printf '%s\n' "$_pl" | tr '|' '\n' | while IFS= read -r _p; do
    [ -n "$_p" ] || continue
    grep -q -a -F -- "$_p" "$@" 2>/dev/null || printf '[%s] ' "$_p"
  done
}
