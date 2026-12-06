#!/bin/sh
# pf27_run.sh STAGE [--check]  - one prefill-speed screen of the port/v0227-prefill branch (specs 1910 / 1911 / 1912).  PC-written 2026-12-05, NOT RUN, NOT queued.
#   pf27fa   spec 1910-pf27-fa-fast-lazy    FA_FAST parity (E0: text identical to FA) + FA_LAZY screen, Qwen3.6 UD-Q4_K_XL     (about 35-45 min ESTIMATE)
#   pf27tim  spec 1911-pf27-timing-chunk    per-phase timing + chunk 4096, Qwen3.6                                              (about 30-40 min ESTIMATE)
#   pf27orn  spec 1912-pf27-ornith-route    Ornith: default / REQUANT_DOWN / PF_GROUPED / REQUANT_DOWN + FA, regime floor 40    (about 60-90 min ESTIMATE)
# ORDER the owner should queue them (nothing here queues anything): 1. the build of build-pf27-102 (branch port/v0227-prefill, the recipe of build-dev27-102) and its ctest (q36_fa_lazy_test is in -L cpu);
#   2. pf27orn (the biggest expected gain: the route), 3. pf27fa (parity FIRST inside the spec: a text difference fa vs fa-fast stops the speed reading), 4. pf27tim.
# Needs on the box (checked by --check): the binary $D/build-pf27-102/strata, the env file $D/env-pf27-102.sh (copy env-dev27-102.sh and replace dev27 by pf27: worktree pf27wt on the branch,
#   exe path, the same ROCm 10.2 environment), the three specs copied into that worktree's bench/specs, the q36 preset copy in its configs/pancake, the screenp function.
# Judging: fast-regime rows only (the Qwen3.6 screens: cold 32K prefill >= 1780 tok/s is the regime floor of the box; the Ornith spec runs with floor 40 because its default arm reads about 70-170 tok/s);
#   void-run checks of the specs' stop rules (engine log: build, library version, 73-row table line, proof lines); the 'prefill timing' line of every timing arm goes into the ledger row.
# Last line: PF27_DONE stage=NAME rc=N.  rc 2 = refused (nothing started); 3 = disk floor; otherwise the run rc.
set -u
STAGE=${1:-}; MODE=${2:-}
D=/home/dan/clone-of-d/pancake-box/leads-test
case "$STAGE" in
  pf27fa)  SPECN=1910-pf27-fa-fast-lazy;  FLOOR=200;;
  pf27tim) SPECN=1911-pf27-timing-chunk;  FLOOR=200;;
  pf27orn) SPECN=1912-pf27-ornith-route;  FLOOR=40;;
  *) echo "usage: $0 pf27fa|pf27tim|pf27orn [--check]"; exit 2;;
esac
fail() { echo "PF27_DONE stage=$STAGE rc=$2 ($1)"; exit "$2"; }
EXE=$D/build-pf27-102/strata
ENVF=$D/env-pf27-102.sh
SCREENP=$D/mrgwt/bench/results/2026-12-02-arch/screenp.sh
R=$D/results
[ -x "$EXE" ] || fail "missing executable $EXE" 2
[ -f "$ENVF" ] || fail "missing env file $ENVF (copy env-dev27-102.sh, dev27 -> pf27)" 2
[ -f "$SCREENP" ] || fail "missing $SCREENP" 2
[ -e "$R/$STAGE.jsonl" ] && fail "$R/$STAGE.jsonl exists: never overwritten" 2
FREE_GB=$(df -P /mnt/pancake 2>/dev/null | awk 'NR==2 {print int($4/1048576)}')
[ "${FREE_GB:-0}" -ge 25 ] || fail "free disk ${FREE_GB:-?} GB below the 25 GB floor" 3
if [ "$STAGE" = pf27orn ]; then
  [ -f /home/dan/clone-of-d/Strata-data/models-new/ornith-Q4_K_M/Ornith-1.5-35B-Q4_K_M.gguf ] || fail "missing the Ornith GGUF" 2
else
  [ -f /home/dan/clone-of-d/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf ] || fail "missing the Qwen3.6 GGUF" 2
fi
set +u; . "$ENVF" || exit 1; set -u      # cd to the pf27 worktree, ABTEST_PYTHON, the ROCm 10.2 environment
. "$SCREENP"
[ -f "bench/specs/$SPECN.json" ] || fail "missing bench/specs/$SPECN.json in $(pwd) (copy the spec in)" 2
[ -f configs/pancake/qwen36-ud-q4_k_xl-q36-box.json ] || fail "missing the q36 preset in $(pwd)/configs/pancake (T-2156)" 2
SHA0=$(sha1sum "$EXE" | cut -d' ' -f1)
echo "PF27 stage=$STAGE spec=$SPECN floor=$FLOOR exe=$EXE sha1=$SHA0 dir=$(pwd)"
[ "$MODE" = "--check" ] && { echo "PF27_DONE stage=$STAGE rc=0 (check only, nothing started)"; exit 0; }
screenp "$STAGE" "$SPECN" "$FLOOR"
RC=$?
SHA1=$(sha1sum "$EXE" | cut -d' ' -f1)
[ "$SHA0" = "$SHA1" ] || echo "PF27 WARNING: the executable changed during the run"
echo "PF27_DONE stage=$STAGE rc=$RC exe=$([ "$SHA0" = "$SHA1" ] && echo same || echo CHANGED)"
exit "$RC"
