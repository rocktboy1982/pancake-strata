#!/bin/sh
# bq27_prep.sh TAG   TAG = q2h | pf27 | q4x | kn27     (box-queue agent 2026-12-06; run as the second part of the mk stage:  sh ... && sh $D/bq27/bq27_prep.sh TAG)
# Makes the worktree $D/<tag>wt of a new test package usable on ROCm 10.2, WITHOUT touching any original:
#   1. the harness of the tree (tools/pancake/ + the box session's name for it) gets the 10.2 stale-table patch that dev27wt / pos27wt already carry on the box (neutralise_stale_table + its one call): a preset env
#      STRATA_HIPBLASLT_TUNING of another key (v0223 stock preset: 100401) is emptied on core-10.2 (otherwise the arm runs without a table: the 12-05 void class).  The tree's file must be the committed
#      blob (md5 94eb301f...) or already patched; the patched file is $D/bq27/hx_ab.py (committed blob + the same two hunks as dev27wt).
#   2. pf27: the q36 preset configs/pancake/qwen36-ud-q4_k_xl-q36-box.json (a box-side file of dev27wt, not in the branch) is copied into the tree if absent.
#   (pf27 / kn27: the env file env-<tag>-102.sh and results/nbmake-<tag>-102.rc come from nb102/nb_make_x.sh; q4x: from bq27_q4x_gate.sh.)
# Never deletes anything; refuses with rc 2 when an input is not as expected.  Last line BQ27_PREP_DONE tag=T rc=N.
set -u
D=/home/dan/clone-of-d/pancake-box/leads-test; R=$D/results
TAG=${1:-}
case "$TAG" in q2h) TREE=$D/q2hwt;; pf27) TREE=$D/pf27wt;; q4x) TREE=$D/q4xwt;; kn27) TREE=$D/kn27wt;; *) echo "usage: bq27_prep.sh q2h|pf27|q4x|kn27"; exit 2;; esac
fail() { echo "BQ27_PREP_DONE tag=$TAG rc=$2 ($1)"; exit "$2"; }
[ -d "$TREE/tools/pancake" ] || fail "no tree $TREE" 2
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
if [ "$TAG" = pf27 ]; then
  P=configs/pancake/qwen36-ud-q4_k_xl-q36-box.json
  [ -f "$TREE/$P" ] || { [ -f "$D/dev27wt/$P" ] || fail "no $D/dev27wt/$P to copy" 2; cat < "$D/dev27wt/$P" > "$TREE/$P" || fail "preset copy" 2; echo "preset copied: $P"; }
fi
echo "BQ27_PREP_DONE tag=$TAG rc=0"
