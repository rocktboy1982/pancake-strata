#!/bin/sh
# tpmake.sh (stage tpmake): build origin/positives (bundle $D/tablepromo/tp.bundle, made on the PC) in its OWN dirs tpwt / build-tp-102 against ROCm core-10.2 (hipBLASLt 1.5.0 = key 100500),
# then place the packaged tuning folder beside the binary the way the engine package does (build-tp-102/tuning/).  NOT RUN.  ESTIMATE (not measured): 20-45 min build (p102make recipe).
# Needs: $D/build-pos/CMakeCache.txt (REFCACHE, options copied), p24wt/bench/results/2026-12-02-arch/p102_make.sh.  Expected head in $D/tablepromo/tp.head (one line: full sha).
D=${D:-/home/dan/clone-of-d/pancake-box/leads-test}
P=$D/tablepromo; R=$D/results; mkdir -p $R
fail() { echo "ERROR tpmake: $2"; echo "$1" > $R/tpmake.rc; echo "TPMAKE_DONE rc=$1"; exit "$1"; }
[ -f $P/tp.bundle ] && [ -f $P/tp.head ] || fail 2 "no $P/tp.bundle or tp.head"
WANT=$(cat $P/tp.head)
[ -f $D/build-pos/CMakeCache.txt ] || fail 2 "no build-pos/CMakeCache.txt"
cd $D/wt || fail 2 "no $D/wt"
git fetch -q -f $P/tp.bundle origin/positives:refs/heads/tphead || fail 2 "bundle fetch"
[ "$(git rev-parse tphead)" = "$WANT" ] || fail 2 "bundle head $(git rev-parse tphead) is not tp.head $WANT"
[ -d $D/tpwt ] || git worktree add -q --detach ../tpwt tphead || fail 2 "worktree add"
git -C $D/tpwt checkout -q -f --detach tphead || fail 2 "checkout"
git -C $D/tpwt log --oneline -1 > $R/tpmake-head.txt; cat $R/tpmake-head.txt
# the table under test must be the repo blob 2b4e6129d (73 rows) and the nightly copy must be disabled
H=$D/tpwt/terminal/tools/hip
[ "$(git -C $D/tpwt hash-object $H/gfx1100-hipblaslt-100500.txt | cut -c1-9)" = 2b4e6129d ] || fail 2 "table blob is not 2b4e6129d"
[ -f $H/gfx1100-hipblaslt-100500-nightly32.txt.disabled ] || fail 2 "nightly32 .disabled file missing"
[ "$(grep -v '^#' $H/gfx1100-hipblaslt-100500.txt | wc -l)" = 74 ] || fail 2 "table is not header + 73 rows"
cp $D/specs-extra/*.json $D/tpwt/bench/specs/ 2>/dev/null
SRC=$D/tpwt B=$D/build-tp-102 REFCACHE=$D/build-pos/CMakeCache.txt TAG=tpmake ALLOW_HEAD_DIFF=1 sh $D/p24wt/bench/results/2026-12-02-arch/p102_make.sh
rc=$?
[ $rc -eq 0 ] && [ -x $D/build-tp-102/strata ] || fail 1 "build-tp-102 build failed rc=$rc"
# packaged folder beside the binary: every gfx1100 .txt table (the .disabled copy is NOT matched, as in the package)
mkdir -p $D/build-tp-102/tuning && cp $H/gfx1100-hipblaslt-*.txt $D/build-tp-102/tuning/ || fail 1 "tuning folder copy"
ls $D/build-tp-102/tuning | tee $R/tpmake-tuning-ls.txt
echo "TPMAKE_DONE rc=0"; echo 0 > $R/tpmake.rc; exit 0
