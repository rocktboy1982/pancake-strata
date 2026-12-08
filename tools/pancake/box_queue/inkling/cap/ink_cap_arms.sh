# ink_cap_arms.sh - sourced by the ink-cap box scripts: the arm table (env, extra engine args, proof string) of spec bench/specs/1202-ink2-mini-cap.json.
# arm_def NAME sets AENV (space separated NAME=value words), AARGS (extra engine args), AGREP (a fixed string the engine log must contain, else the arm is INERT).
# NOT RUN (PC session 2026-12-03).
arm_def() {
  AENV=""; AARGS=""; AGREP=""
  case "$1" in
    stock) ;;
    dec16) AENV="STRATA_INK_DEC_SPLITS=16 STRATA_INK_DEC_SPLITS_MIN_CTX=0"; AGREP="STRATA_INK_DEC_SPLITS=16:";;
    gqa) AENV="STRATA_INK_GQA_SHARED=1"; AGREP="STRATA_INK_GQA_SHARED=1: global-visit attention";;
    gqa32) AENV="STRATA_INK_GQA_SHARED=1 STRATA_INK_GQA_SPLITS=32 STRATA_INK_GQA_CHUNK=128"; AGREP="STRATA_INK_GQA_SHARED=1: global-visit attention";;
    int8) AENV="STRATA_INK_KV_INT8=1"; AGREP="STRATA_INK_KV_INT8=1 (changes the output)";;
    gqaint8) AENV="STRATA_INK_GQA_SHARED=1 STRATA_INK_KV_INT8=1"; AGREP="STRATA_INK_KV_INT8=1 (changes the output)";;
    fp8) AARGS="--kv fp8"; AGREP="";;
    kvcost) AENV="STRATA_INK_DF2_KV_COST=0.54"; AGREP="STRATA_INK_DF2_KV_COST=0.54:";;
    gqakv) AENV="STRATA_INK_GQA_SHARED=1 STRATA_INK_DF2_KV_COST=0.54"; AGREP="STRATA_INK_DF2_KV_COST=0.54:";;
    ecap0) AENV="STRATA_INK_VERIFY_ECAP=0"; AGREP="STRATA_INK_VERIFY_ECAP=0 (changes the output)";;
    ecap1) AENV="STRATA_INK_VERIFY_ECAP=1"; AGREP="STRATA_INK_VERIFY_ECAP=1 (changes the output)";;
    ecap2) AENV="STRATA_INK_VERIFY_ECAP=2"; AGREP="STRATA_INK_VERIFY_ECAP=2 (changes the output)";;
    ecap3) AENV="STRATA_INK_VERIFY_ECAP=3"; AGREP="STRATA_INK_VERIFY_ECAP=3 (changes the output)";;
    ecap2gqa) AENV="STRATA_INK_VERIFY_ECAP=2 STRATA_INK_GQA_SHARED=1"; AGREP="STRATA_INK_VERIFY_ECAP=2 (changes the output)";;
    *) return 1;;
  esac
  return 0
}
