# ikh_arms.sh - sourced by ikh_http.sh.  Arm table of the port/v0227-inkling box program (specs 1940-1943).  PC-written 2026-12-06, NOT RUN.
#   ikh_arm_def NAME  sets  AENV (env words)  DRAFT (dflash2|off)  PAR (--parallel)  EXE  AGREPL ('|' separated proof strings: ALL must be in the engine / server log, else the arm is INERT).
D0=/home/dan/clone-of-d/pancake-box/leads-test
IKH_BIN=$D0/bin/ink-ikh.bin      # stage ikhmake (branch port/v0227-inkling)
DEV_BIN=$D0/bin/ink-dev27.bin    # stage nbink-dev27
P0="[ink-hip] dispatch guard: max_prefill_chunk"
LKP="prompt-lookup drafts"
ikh_arm_def() {
  AENV=""; DRAFT=dflash2; PAR=1; EXE=$IKH_BIN; AGREPL="$P0"
  case "$1" in
    stock|stocklate) ;;
    nodraft) DRAFT=off;;
    lookup4)        AENV="STRATA_INK_LOOKUP=4"; AGREPL="$P0|STRATA_INK_LOOKUP=4: $LKP";;
    lookup3)        AENV="STRATA_INK_LOOKUP=3"; AGREPL="$P0|STRATA_INK_LOOKUP=3: $LKP";;
    lookup5)        AENV="STRATA_INK_LOOKUP=5"; AGREPL="$P0|STRATA_INK_LOOKUP=5: $LKP";;
    lookup4-max3)   AENV="STRATA_INK_LOOKUP=4 STRATA_INK_LOOKUP_MAX=3"; AGREPL="$P0|STRATA_INK_LOOKUP=4: $LKP|up to 3 draft tokens";;
    lookup4-nodraft) AENV="STRATA_INK_LOOKUP=4"; DRAFT=off; AGREPL="$P0|STRATA_INK_LOOKUP=4: $LKP";;
    A1|A2|B1|B2)   EXE=$DEV_BIN;;
    single|single-late) EXE=$DEV_BIN;;
    conc2)         EXE=$DEV_BIN; PAR=2;;
    dev|devlate)   EXE=$DEV_BIN;;
    trace)         EXE=$DEV_BIN; AENV="STRATA_INK_ROUTE_TRACE=$RES/ikh/route-trace.txt"; AGREPL="$P0|STRATA_INK_ROUTE_TRACE";;
    *) return 1;;
  esac
  return 0
}
ikh_proofs_missing() {
  _pl=$1; shift
  printf '%s\n' "$_pl" | tr '|' '\n' | while IFS= read -r _p; do
    [ -n "$_p" ] || continue
    grep -q -a -F -- "$_p" "$@" 2>/dev/null || printf '[%s] ' "$_p"
  done
}
