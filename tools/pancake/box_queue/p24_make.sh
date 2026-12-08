#!/bin/sh
# p24make.sh: worktree p24wt of port/v0224 (bundle port-v0224.bundle, upstream v0.2.24 + the positives port), symlink build-hip -> build-p24, full build with tests ON
# (build4.sh flags = the recipe's plus the box's HIP flags: HIP gfx1100 Release, STRATA_BUILD_TESTS=ON, STRATA_BUILD_CONVERSATION_TESTS=ON).
# Needs on the box: $D/port-v0224.bundle (copy it there first), $D/build4.sh (as for pos4make).  Does not touch poswt / pos2wt / build-pos*.
D=/home/dan/clone-of-d/pancake-box/leads-test
[ -f $D/port-v0224.bundle ] || { echo "ERROR: $D/port-v0224.bundle missing"; exit 1; }
cd $D/wt && git fetch -q -f ../port-v0224.bundle port/v0224:refs/heads/p24head || { echo "ERROR fetch"; exit 1; }
[ -d $D/p24wt ] || git worktree add -q --detach ../p24wt p24head || { echo "ERROR worktree"; exit 1; }
git -C $D/p24wt checkout -q -f --detach p24head || { echo "ERROR checkout"; exit 1; }
mkdir -p $D/results
git -C $D/p24wt log --oneline -1 > $D/results/p24make-head.txt; cat $D/results/p24make-head.txt
mkdir -p $D/specs-extra; cp $D/specs-extra/*.json $D/p24wt/bench/specs/ 2>/dev/null
ln -sfn $D/build-p24 $D/p24wt/build-hip
echo "build start $(date +%T)"; T0=$(date +%s)
sh $D/build4.sh $D/p24wt $D/build-p24 ON
rc=$?
[ $rc -eq 0 ] || echo "ERROR: build4.sh failed rc=$rc (configure or build)"
echo "p24make rc=$rc duration $(( $(date +%s) - T0 )) s (end $(date +%T))"
grep -E "^FAILED" $D/build-p24/build.log | sed -E "s/^FAILED: //" | cut -c1-140 | sort -u | head -40 > $D/results/p24make-failed-targets.txt; echo "failed targets: $(wc -l < $D/results/p24make-failed-targets.txt)"; cat $D/results/p24make-failed-targets.txt
ls -l --time-style=+%F_%T $D/build-p24/strata | cut -c1-120
[ $rc -eq 0 ] || exit 1
[ -x $D/build-p24/strata ] || { echo "ERROR: build-p24/strata does not exist after the build"; exit 1; }
exit 0
