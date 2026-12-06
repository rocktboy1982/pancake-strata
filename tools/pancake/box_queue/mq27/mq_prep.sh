#!/bin/sh
# mq_prep.sh mq27w|mq27   (box-queue agent 2026-12-06; second part of the stages mqmw / mqmk:  sh mq_run.sh mqmw && sh mq_prep.sh mq27w)
# Makes the MQ27 harness tree $D/mq27wt (worktree of branch port/v0227-mmq, made by stage mqmw) usable on ROCm 10.2 WITHOUT touching any original, and writes the env file of the build:
#   1. harness patch: tools/pancake/abtest.py of the tree must be the committed blob (md5 94eb301f...) or already carry neutralise_stale_table; the patched copy is $D/bq27/hx_ab.py (same two hunks as dev27wt)
#      (the pushed branch lacks them: without them the rd_run gate refuses, and the 100401-table void class recurs).
#   2. the q36 preset configs/pancake/qwen36-ud-q4_k_xl-q36-box.json (box-side file of dev27wt, not in the branch) is copied into the tree if absent.
#   3b. results/nbmake-TAG-102.rc = 0 (see the end of the file).
#   3. env-mq27w-102.sh (build-mq27w-102) or env-mq27-102.sh (build-mq27-102 = v0.2.15 oracle): text substitution of env-pf27-102.sh (pf27wt -> mq27wt, build-pf27-102 -> build-TAG-102); both cd into mq27wt
#      (the ONE harness tree).  An existing file that was not generated here is refused.
# Never deletes anything; rc 2 on any unexpected input.  Last line MQ_PREP_DONE tag=T rc=N.
set -u
D=/home/dan/clone-of-d/pancake-box/leads-test
TAG=${1:-}
case "$TAG" in mq27w|mq27) ;; *) echo "usage: mq_prep.sh mq27w|mq27"; exit 2;; esac
TREE=$D/mq27wt
fail() { echo "MQ_PREP_DONE tag=$TAG rc=$2 ($1)"; exit "$2"; }
[ -d "$TREE/tools/pancake" ] || fail "no tree $TREE (stage mqmw makes it)" 2
HX=$D/bq27/hx_ab.py; [ -f "$HX" ] || fail "no $HX" 2
H=$TREE/tools/pancake/abtest.py
if grep -q -a "def neutralise_stale_table" < "$H"; then echo "harness already patched"
else
  M=$(md5sum < "$H" | cut -d' ' -f1)
  [ "$M" = 94eb301f885fb00111c8ec7b973e3da2 ] || fail "harness md5 $M is not the committed blob 94eb301f...: not patched" 2
  cat < "$HX" > "$H.new.$$" && mv "$H.new.$$" "$H" || fail "cannot write the patched harness" 2
fi
python3 -I -c "import ast,sys; ast.parse(sys.stdin.read())" < "$H" || fail "patched harness does not parse" 2
grep -q -a "neutralise_stale_table(cfg_path, rocm_root)" < "$H" && grep -q -a "def rocm_root_for_config" < "$H" || fail "harness lacks the 10.2 functions" 2
echo "harness of $TREE: 10.2 patch present (md5 $(md5sum < "$H" | cut -d' ' -f1))"
P=configs/pancake/qwen36-ud-q4_k_xl-q36-box.json
[ -f "$TREE/$P" ] || { [ -f "$D/dev27wt/$P" ] || fail "no $D/dev27wt/$P to copy" 2; cat < "$D/dev27wt/$P" > "$TREE/$P" || fail "preset copy" 2; echo "preset copied: $P"; }
SRCF=$D/env-pf27-102.sh; [ -f "$SRCF" ] || fail "no $SRCF" 2
BT=$TAG-102; OUTF=$D/env-$BT.sh; TMPF=$OUTF.tmp.$$
{ echo "# nb_env.sh generated $(date '+%F %T') for build-$BT from env-pf27-102.sh (text substitution only; mq_prep.sh)"
  sed -e "s#build-pf27-102#build-$BT#g" -e "s#pf27wt#mq27wt#g" -e "s#env-pf27-102[.]sh#env-$BT.sh#g" "$SRCF"; } > "$TMPF" || { rm -f "$TMPF"; fail "env write" 2; }
if [ -f "$OUTF" ]; then
  if [ "$(sed 1d "$OUTF")" = "$(sed 1d "$TMPF")" ]; then rm -f "$TMPF"; echo "env file $OUTF same content (kept)"
  else head -1 "$OUTF" | grep -q '^# nb_env.sh generated' || { rm -f "$TMPF"; fail "$OUTF exists and was not generated here" 2; }; mv "$TMPF" "$OUTF"; echo "env file $OUTF replaced"; fi
else mv "$TMPF" "$OUTF" || fail "cannot write $OUTF" 2; echo "env file $OUTF written"; fi
grep -q "build-$BT/strata" "$OUTF" && grep -q "cd \$D/mq27wt" "$OUTF" || fail "env file lacks the build / tree names" 2
# usable-gate of the rd_run copy + the queue preflight (nb102m/rd_run.sh): results/nbmake-TAG-102.rc = 0.  This script runs only after the build stage of mq_run.sh ended rc 0 (&&).
echo 0 > "$D/results/nbmake-$BT.rc" || fail "cannot write results/nbmake-$BT.rc" 2
echo "MQ_PREP_DONE tag=$TAG rc=0"
