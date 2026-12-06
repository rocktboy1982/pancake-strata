#!/bin/sh
# pos2make.sh: worktree of origin/dev (bundle pos2.bundle), extra spec files, symlink build-hip -> build-pos2, full build with tests ON (build4.sh flags = the recipe's plus the box's HIP flags)
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/wt && git fetch -q -f ../pos2.bundle origin/positives:refs/heads/pos2head || { echo "ERROR fetch"; exit 1; }
[ -d $D/pos2wt ] || git worktree add -q --detach ../pos2wt pos2head || { echo "ERROR worktree"; exit 1; }
git -C $D/pos2wt checkout -q -f --detach pos2head || { echo "ERROR checkout"; exit 1; }
git -C $D/pos2wt log --oneline -1 > $D/results/pos2make-head.txt; cat $D/results/pos2make-head.txt
mkdir -p $D/specs-extra; cp $D/specs-extra/*.json $D/pos2wt/bench/specs/ 2>/dev/null
ln -sfn $D/build-pos2 $D/pos2wt/build-hip
echo "build start $(date +%T)"; T0=$(date +%s)
sh $D/build4.sh $D/pos2wt $D/build-pos2 ON
rc=$?
[ $rc -eq 0 ] || echo "ERROR: build4.sh failed rc=$rc (configure or build)"
echo "pos2make rc=$rc duration $(( $(date +%s) - T0 )) s (end $(date +%T))"
grep -E "^FAILED" $D/build-pos2/build.log | sed -E "s/^FAILED: //" | cut -c1-140 | sort -u | head -40 > $D/results/pos2make-failed-targets.txt; echo "failed targets: $(wc -l < $D/results/pos2make-failed-targets.txt)"; cat $D/results/pos2make-failed-targets.txt
ls -l --time-style=+%F_%T $D/build-pos2/strata | cut -c1-120
[ $rc -eq 0 ] || exit 1
[ -x $D/build-pos2/strata ] || { echo "ERROR: build-pos2/strata does not exist after the build"; exit 1; }
exit 0
