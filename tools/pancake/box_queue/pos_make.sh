#!/bin/sh
# posmake.sh: worktree of origin/dev (bundle pos.bundle), extra spec files, symlink build-hip -> build-pos, full build with tests ON (build4.sh flags = the recipe's plus the box's HIP flags)
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/wt && git fetch -q -f ../pos.bundle origin/positives:refs/heads/poshead || { echo "ERROR fetch"; exit 1; }
[ -d $D/poswt ] || git worktree add -q --detach ../poswt poshead || { echo "ERROR worktree"; exit 1; }
git -C $D/poswt checkout -q -f --detach poshead || { echo "ERROR checkout"; exit 1; }
git -C $D/poswt log --oneline -1 > $D/results/posmake-head.txt; cat $D/results/posmake-head.txt
mkdir -p $D/specs-extra; cp $D/specs-extra/*.json $D/poswt/bench/specs/ 2>/dev/null
ln -sfn $D/build-pos $D/poswt/build-hip
echo "build start $(date +%T)"; T0=$(date +%s)
sh $D/build4.sh $D/poswt $D/build-pos ON
rc=$?
[ $rc -eq 0 ] || echo "ERROR: build4.sh failed rc=$rc (configure or build)"
echo "posmake rc=$rc duration $(( $(date +%s) - T0 )) s (end $(date +%T))"
grep -E "^FAILED" $D/build-pos/build.log | sed -E "s/^FAILED: //" | cut -c1-140 | sort -u | head -40 > $D/results/posmake-failed-targets.txt; echo "failed targets: $(wc -l < $D/results/posmake-failed-targets.txt)"; cat $D/results/posmake-failed-targets.txt
ls -l --time-style=+%F_%T $D/build-pos/strata | cut -c1-120
[ $rc -eq 0 ] || exit 1
[ -x $D/build-pos/strata ] || { echo "ERROR: build-pos/strata does not exist after the build"; exit 1; }
exit 0
