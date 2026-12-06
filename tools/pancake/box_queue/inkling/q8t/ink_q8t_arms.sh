# ink_q8t_arms.sh - sourced AFTER ink_cmb_common.sh (so proofs_missing of ink_cmb_arms.sh exists).  The arms of the Inkling Q8 trunk / unembedding screen.
#   q8t_arm_def NAME -> AENV (env words), AARGS (extra engine args, none here), AGREPL (proof strings separated by '|': EVERY one must be in the engine log, else the arm is INERT),
#                       AGREP (the first proof), AEXPECT (exact | notexact; every q8 arm is LOSSY = notexact).
# Env names: STRATA_INK_Q8_TRUNK=1 (dense attention Q8_G32 for one-token steps and <= 16-row windows), STRATA_INK_Q8_TRUNK_WO=0 (keep wo on the fused BF16 kernel), STRATA_INK_Q8_UNEMBED=1 (Q8_ROW unembedding).
# Proof lines come from engine/src/inkling2/hip/ink_hip_q8trunk.h (trunk_line / unembed_line) and ink_hip_combo.h of branch tx-inkq8; stage inkq8build greps the same strings in the binary.
#   trunk:    "[ink-halo] STRATA_INK_Q8_TRUNK=1 (LOSSY: ...): N of 24 layers hold a Q8 copy (..); qkv+r+gate Q8 on N layers, wo Q8 on N layers (STRATA_INK_Q8_TRUNK_WO=1)"   (printed only when the card gate passed)
#   unembed:  "[ink-hip] STRATA_INK_Q8_UNEMBED=1 (LOSSY): unembedding R x C format F -> Q8_ROW (..)"  OR  "... unembedding left unchanged (format F, ..): it is already held at 8 bit or less ..."
#   rule:     "[ink-hip] combination rule: STRATA_INK_Q8_TRUNK / STRATA_INK_Q8_UNEMBED (LOSSY weight quantisation; ...)"
# An unembedding that the file already holds at <= 8 bit is NOT converted: the arm is then identical to its trunk-only twin ("left unchanged" = NOOP, see ink_q8t_screen.sh).
Q8P_TRUNK="STRATA_INK_Q8_TRUNK=1 (LOSSY"
Q8P_WO1="STRATA_INK_Q8_TRUNK_WO=1)"
Q8P_WO0="STRATA_INK_Q8_TRUNK_WO=0)"
Q8P_UNEMB="STRATA_INK_Q8_UNEMBED=1 (LOSSY"
Q8P_RULE="combination rule: STRATA_INK_Q8_TRUNK / STRATA_INK_Q8_UNEMBED (LOSSY"
q8t_arm_def() {
  AENV=""; AARGS=""; AGREP=""; AGREPL=""; AEXPECT=notexact
  case "$1" in
    stock|stock2|stocklate|stockbin|stockbinlate) AEXPECT=exact;;
    q8trunk)   AENV="STRATA_INK_Q8_TRUNK=1";                               AGREPL="$Q8P_TRUNK|$Q8P_WO1|$Q8P_RULE";;
    q8qkv)     AENV="STRATA_INK_Q8_TRUNK=1 STRATA_INK_Q8_TRUNK_WO=0";      AGREPL="$Q8P_TRUNK|$Q8P_WO0|$Q8P_RULE";;
    q8unembed) AENV="STRATA_INK_Q8_UNEMBED=1";                             AGREPL="$Q8P_UNEMB|$Q8P_RULE";;
    q8both)    AENV="STRATA_INK_Q8_TRUNK=1 STRATA_INK_Q8_UNEMBED=1";       AGREPL="$Q8P_TRUNK|$Q8P_WO1|$Q8P_UNEMB|$Q8P_RULE";;
    *) return 1;;
  esac
  AGREP=${AGREPL%%|*}
  return 0
}
