#!/bin/sh
# posguard_make.sh (stage posguard-make): the v0.2.24 positives-line worktree p24wt moved to branch pos-guard-box (bundle posguard.bundle = ac2797d7d..pos-guard-box:
# the cost-aware adaptive-tier guard STRATA_ADAPT_COST_GUARD / STRATA_SWAP_BUDGET_FIX / STRATA_ADAPT_COST_SHARE + spec 1150-pos-iq3s-guard), rebuilt into build-p24 with build4.sh (tests ON).
# Box job, NOT RUN (PC session 2026-12-03).  Modelled on d24all_make.sh.
# The bundle's prerequisite is ac2797d7d (the v0.2.24 port head the box already has: results/p24make-head.txt, p24wt HEAD).  The engine tree of origin/positives is identical to
# ac2797d7d's (positives differs there only in docs, setup and terminal files), so the bundle carries the two guard commits cherry-picked onto ac2797d7d (a pick of pos-guard 85efc430a, 5afdf9927).
# Needs on the box: $D/posguard.bundle (copy it there first), $D/wt with commit ac2797d7d, $D/p24wt, $D/build4.sh, $D/build-p24.
# Keeps the previous binary as build-p24/strata.before-posguard (never overwritten by a second run).  Last line: POSGUARD_MAKE_DONE rc=N.
set -u
D=/home/dan/clone-of-d/pancake-box/leads-test
PREREQ=ac2797d7d
RES=$D/results
fail() { echo "ERROR posguard_make: $2"; mkdir -p $RES; echo "$1" > $RES/posguard_make.rc; echo "POSGUARD_MAKE_DONE rc=$1"; exit "$1"; }
mkdir -p $RES
[ -f $D/posguard.bundle ] || fail 2 "$D/posguard.bundle missing (copy it to the box first)"
[ -f $D/build4.sh ] || fail 2 "$D/build4.sh missing"
[ -d $D/wt ] || fail 2 "$D/wt missing"
[ -d $D/p24wt ] || fail 2 "$D/p24wt missing (run p24make first)"
[ -x $D/build-p24/strata ] || fail 2 "build-p24/strata missing (run p24make first: the previous binary is kept as strata.before-posguard)"
if pgrep -f "[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[c]test|[t]une_hipblaslt|[r]ocprof" >/dev/null 2>&1; then fail 3 "the box is busy (engine / test / tuner running): not starting"; fi
cd $D/wt || fail 2 "cd $D/wt"
git cat-file -e $PREREQ || fail 4 "prerequisite $PREREQ (v0.2.24 port head) missing in $D/wt: run p24make first"
git bundle verify $D/posguard.bundle > $RES/posguard-bundle-verify.txt 2>&1 || { cat $RES/posguard-bundle-verify.txt; fail 4 "bundle verify failed (prerequisite commit missing?)"; }
git fetch -q -f $D/posguard.bundle pos-guard-box:refs/heads/posguard || fail 5 "bundle fetch failed"
git -C $D/p24wt checkout -q -f --detach posguard || fail 5 "checkout posguard in p24wt failed"
git -C $D/p24wt log --oneline -1 > $RES/posguard-head.txt; cat $RES/posguard-head.txt
[ -f $D/p24wt/bench/specs/1150-pos-iq3s-guard.json ] || fail 5 "spec 1150-pos-iq3s-guard.json not in the checked-out tree"
[ -f $D/p24wt/engine/include/strata/program/adapt_cost_guard.hpp ] || fail 5 "adapt_cost_guard.hpp not in the checked-out tree"
ln -sfn $D/build-p24 $D/p24wt/build-hip
[ -x $D/build-p24/strata.before-posguard ] || cp -p $D/build-p24/strata $D/build-p24/strata.before-posguard || fail 6 "cannot keep the previous binary"
sha256sum $D/build-p24/strata.before-posguard > $RES/posguard-before.sha256
echo "build start $(date +%T)"; T0=$(date +%s)
sh $D/build4.sh $D/p24wt $D/build-p24 ON > $RES/posguard.build.out 2>&1
rc=$?
echo "BUILD_RC=$rc duration $(( $(date +%s) - T0 )) s (end $(date +%T))"
tail -5 $RES/posguard.build.out
grep -E "^FAILED" $D/build-p24/build.log 2>/dev/null | sed -E "s/^FAILED: //" | cut -c1-140 | sort -u | head -20 > $RES/posguard-failed-targets.txt; echo "failed targets: $(wc -l < $RES/posguard-failed-targets.txt)"; cat $RES/posguard-failed-targets.txt
[ $rc -eq 0 ] || fail 7 "build4.sh failed rc=$rc (configure or build); the previous binary is build-p24/strata.before-posguard"
[ -x $D/build-p24/strata ] || fail 7 "build-p24/strata missing after the build"
[ "$D/build-p24/strata" -nt "$D/build-p24/strata.before-posguard" ] || fail 7 "build-p24/strata is not newer than strata.before-posguard: nothing was rebuilt"
sha256sum $D/build-p24/strata | tee $RES/posguard-after.sha256
ls -l --time-style=+%F_%T $D/build-p24/strata | cut -c1-120
for t in swap_budget_test adapt_cost_guard_test kmiss_tier_test; do
  f=$(find $D/build-p24 -name $t -type f | head -1)
  if [ -n "$f" ]; then "$f" > $RES/posguard-$t.txt 2>&1 && echo "$t: ok" || { echo "$t: FAILED"; cat $RES/posguard-$t.txt; fail 8 "$t failed"; }
  else fail 8 "$t binary not found in build-p24 (tests ON expected)"; fi
done
echo "0" > $RES/posguard_make.rc
echo "POSGUARD_MAKE_DONE rc=0"
