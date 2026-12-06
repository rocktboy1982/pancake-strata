# ink_chain_arms.sh (= ink_all_arms.sh + the ink-port1 triage arms of spec 1201 + stockbin) - sourced by the ink-all box scripts: the arm table (env, extra engine args, proof string) of spec bench/specs/1204-ink2-mini-all.json.
# arm_def NAME sets AENV (space separated NAME=value words), AARGS (extra engine args), AGREP (a fixed string the engine log must contain, else the arm is INERT),
# NOTE name clash resolved: dec16 here is the ink-port1 meaning (STRATA_INK_DEC_SPLITS=16, from position 8192); the ink-cap comparator 'dec16' (MIN_CTX=0) is dec16-allctx.
# AEXACT (yes = every active switch is bit-exact, so tokens and [HASH] lines must equal stock; no = compare by greedy agreement).
# A name f<number> is STRATA_INK_DEC_FUSE=<number> alone (exact).  NOT RUN (PC session 2026-12-03).
arm_def() {
  AENV=""; AARGS=""; AGREP=""; AEXACT=yes
  case "$1" in
    stock|stock2|stocklate|stockbin|stockbinlate) ;;   # stockbin* run $STOCK_BIN (the shipped binary) in ink_chain_bench.sh; the others run $BIN
    f[0-9]|f[0-9][0-9])
      _an=${1#f}   # NOT n: the callers (ink_chain_parity.sh) loop on n
      [ "$_an" -le 63 ] || return 1
      AENV="STRATA_INK_DEC_FUSE=$_an"
      [ "$_an" = 0 ] || AGREP="STRATA_INK_DEC_FUSE=$_an: exact decode fusions on";;
    fuse63) AENV="STRATA_INK_DEC_FUSE=63"; AGREP="STRATA_INK_DEC_FUSE=63: exact decode fusions on";;
    sync-h2d) AENV="STRATA_INK_SYNC_H2D=1"; AGREP="STRATA_INK_SYNC_H2D=1: per-batch descriptors"; AEXACT=yes;;
    dec8) AENV="STRATA_INK_DEC_SPLITS=8"; AGREP="STRATA_INK_DEC_SPLITS=8: decode attention"; AEXACT=no;;
    dec16) AENV="STRATA_INK_DEC_SPLITS=16"; AGREP="STRATA_INK_DEC_SPLITS=16: decode attention"; AEXACT=no;;
    dec16-allctx) AENV="STRATA_INK_DEC_SPLITS=16 STRATA_INK_DEC_SPLITS_MIN_CTX=0"; AGREP="STRATA_INK_DEC_SPLITS=16: decode attention"; AEXACT=no;;
    gfx11fast) AENV="STRATA_INK_GFX11_FAST=1"; AGREP="STRATA_INK_GFX11_FAST=1: Strix Halo fast set"; AEXACT=no;;
    p1all) AENV="STRATA_INK_SYNC_H2D=1 STRATA_INK_DEC_SPLITS=16 STRATA_INK_GFX11_FAST=1"; AGREP="STRATA_INK_GFX11_FAST=1: Strix Halo fast set"; AEXACT=no;;
    gqa) AENV="STRATA_INK_GQA_SHARED=1"; AGREP="STRATA_INK_GQA_SHARED=1: global-visit attention"; AEXACT=no;;
    best) AENV="STRATA_INK_DEC_FUSE=63 STRATA_INK_GQA_SHARED=1"; AGREP="combination rule: STRATA_INK_GQA_SHARED=1 replaces the split-KV part"; AEXACT=no;;
    gqa32) AENV="STRATA_INK_GQA_SHARED=1 STRATA_INK_GQA_SPLITS=32 STRATA_INK_GQA_CHUNK=128"; AGREP="STRATA_INK_GQA_SHARED=1: global-visit attention"; AEXACT=no;;
    gqaint8) AENV="STRATA_INK_GQA_SHARED=1 STRATA_INK_KV_INT8=1"; AGREP="STRATA_INK_KV_INT8=1 (changes the output)"; AEXACT=no;;
    fp8) AARGS="--kv fp8"; AEXACT=no;;
    kvcost) AENV="STRATA_INK_DF2_KV_COST=0.54"; AGREP="STRATA_INK_DF2_KV_COST=0.54:"; AEXACT=no;;
    gqakv) AENV="STRATA_INK_GQA_SHARED=1 STRATA_INK_DF2_KV_COST=0.54"; AGREP="STRATA_INK_DF2_KV_COST=0.54:"; AEXACT=no;;
    ecap0|ecap1|ecap2|ecap3) _an=${1#ecap}; AENV="STRATA_INK_VERIFY_ECAP=$_an"; AGREP="STRATA_INK_VERIFY_ECAP=$_an (changes the output)"; AEXACT=no;;
    ecap2gqa) AENV="STRATA_INK_VERIFY_ECAP=2 STRATA_INK_GQA_SHARED=1"; AGREP="STRATA_INK_VERIFY_ECAP=2 (changes the output)"; AEXACT=no;;
    int8) AENV="STRATA_INK_KV_INT8=1"; AGREP="STRATA_INK_KV_INT8=1 (changes the output)"; AEXACT=no;;
    lossy) AENV="STRATA_INK_DEC_FUSE=63 STRATA_INK_GQA_SHARED=1 STRATA_INK_KV_INT8=1"; AGREP="bit 2 is off"; AEXACT=no;;
    ecapbest) AENV="STRATA_INK_DEC_FUSE=63 STRATA_INK_GQA_SHARED=1 STRATA_INK_VERIFY_ECAP=2 STRATA_INK_DF2_KV_COST=0.54"; AGREP="STRATA_INK_VERIFY_ECAP=2 (changes the output)"; AEXACT=no;;
    trace) AENV="STRATA_INK_ROUTE_TRACE=$RES/inkall-trace.txt"; AGREP="STRATA_INK_ROUTE_TRACE=";;
    *) return 1;;
  esac
  return 0
}
