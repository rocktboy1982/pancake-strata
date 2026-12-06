#!/bin/sh
# d24iq3_make.sh (stage d24iq3-make): the dev24 worktree d24wt moved to branch dev24-iq3 (bundle dev24-iq3p.bundle = 617b9f709..dev24-iq3-place: the cost-aware adaptive-tier controller,
# STRATA_ADAPT_COST_GUARD / STRATA_SWAP_BUDGET_FIX / STRATA_ADAPT_COST_SHARE, spec 1130), rebuilt into build-d24 with build4.sh (tests ON, as d24_make.sh).
# Box job, NOT RUN (PC session 2026-12-02).  Modelled on d24_make.sh and mrg_make4.sh.
# Needs on the box: $D/dev24-iq3p.bundle (copy it there first), $D/wt with commit 617b9f709 (d24_make.sh fetched it as refs/heads/d24head), $D/d24wt, $D/build4.sh, $D/build-d24.
# Keeps the previous binary as build-d24/strata.before-d24iq3 (never overwritten by a second run).  Last line: D24IQ3_MAKE_DONE rc=N.
set -u
D=/home/dan/clone-of-d/pancake-box/leads-test
PREREQ=617b9f709
RES=$D/results
fail() { echo "ERROR d24iq3_make: $2"; mkdir -p $RES; echo "$1" > $RES/d24iq3_make.rc; echo "D24IQ3_MAKE_DONE rc=$1"; exit "$1"; }
mkdir -p $RES
[ -f $D/dev24-iq3p.bundle ] || fail 2 "$D/dev24-iq3p.bundle missing (copy it to the box first)"
[ -f $D/build4.sh ] || fail 2 "$D/build4.sh missing"
[ -d $D/wt ] || fail 2 "$D/wt missing"
[ -d $D/d24wt ] || fail 2 "$D/d24wt missing (run d24make first)"
[ -x $D/build-d24/strata ] || fail 2 "build-d24/strata missing (run d24make first: the previous binary is kept as strata.before-d24iq3)"
if pgrep -f "[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[c]test|[t]une_hipblaslt|[r]ocprof" >/dev/null 2>&1; then fail 3 "the box is busy (engine / test / tuner running): not starting"; fi
cd $D/wt || fail 2 "cd $D/wt"
git cat-file -e $PREREQ || fail 4 "prerequisite $PREREQ (dev24 head) missing in $D/wt: run d24make first"
git bundle verify $D/dev24-iq3p.bundle > $RES/d24iq3-bundle-verify.txt 2>&1 || { cat $RES/d24iq3-bundle-verify.txt; fail 4 "bundle verify failed (prerequisite commit missing?)"; }
git fetch -q -f $D/dev24-iq3p.bundle dev24-iq3-place:refs/heads/d24iq3 || fail 5 "bundle fetch failed"
git -C $D/d24wt checkout -q -f --detach d24iq3 || fail 5 "checkout d24iq3 in d24wt failed"
git -C $D/d24wt log --oneline -1 > $RES/d24iq3-head.txt; cat $RES/d24iq3-head.txt
[ -f $D/d24wt/bench/specs/1132-v24-iq3s-place.json ] || fail 5 "spec 1130-v24-iq3s-ctl.json not in the checked-out tree"
ln -sfn $D/build-d24 $D/d24wt/build-hip
[ -x $D/build-d24/strata.before-d24iq3 ] || cp -p $D/build-d24/strata $D/build-d24/strata.before-d24iq3 || fail 6 "cannot keep the previous binary"
sha256sum $D/build-d24/strata.before-d24iq3 > $RES/d24iq3-before.sha256
echo "build start $(date +%T)"; T0=$(date +%s)
sh $D/build4.sh $D/d24wt $D/build-d24 ON > $RES/d24iq3.build.out 2>&1
rc=$?
echo "BUILD_RC=$rc duration $(( $(date +%s) - T0 )) s (end $(date +%T))"
tail -5 $RES/d24iq3.build.out
grep -E "^FAILED" $D/build-d24/build.log 2>/dev/null | sed -E "s/^FAILED: //" | cut -c1-140 | sort -u | head -20 > $RES/d24iq3-failed-targets.txt; echo "failed targets: $(wc -l < $RES/d24iq3-failed-targets.txt)"; cat $RES/d24iq3-failed-targets.txt
[ $rc -eq 0 ] || fail 7 "build4.sh failed rc=$rc (configure or build); the previous binary is build-d24/strata.before-d24iq3"
[ -x $D/build-d24/strata ] || fail 7 "build-d24/strata missing after the build"
[ "$D/build-d24/strata" -nt "$D/build-d24/strata.before-d24iq3" ] || fail 7 "build-d24/strata is not newer than strata.before-d24iq3: nothing was rebuilt"
sha256sum $D/build-d24/strata | tee $RES/d24iq3-after.sha256
ls -l --time-style=+%F_%T $D/build-d24/strata | cut -c1-120
for t in swap_budget_test adapt_cost_guard_test resident_dup_test resident_thp_test place_score_test; do
  f=$(find $D/build-d24 -name $t -type f | head -1)
  if [ -n "$f" ]; then "$f" > $RES/d24iq3-$t.txt 2>&1 && echo "$t: ok" || { echo "$t: FAILED"; cat $RES/d24iq3-$t.txt; fail 8 "$t failed"; }
  else echo "WARN: $t binary not found in build-d24"; fi
done
echo "0" > $RES/d24iq3_make.rc
echo "D24IQ3_MAKE_DONE rc=0"
