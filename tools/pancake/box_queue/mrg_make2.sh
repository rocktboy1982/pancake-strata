#!/bin/sh
# mrgmake2.sh: worktree of origin/dev (bundle dev4.bundle), extra spec files, symlink build-hip -> build-mrg, full build with tests ON (build4.sh flags = the recipe's plus the box's HIP flags)
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/wt && git fetch -q -f ../dev4.bundle origin/dev:refs/heads/mrghead || { echo "ERROR fetch"; exit 1; }
[ -d $D/mrgwt ] || git worktree add -q --detach ../mrgwt mrghead || { echo "ERROR worktree"; exit 1; }
git -C $D/mrgwt checkout -q -f --detach mrghead || { echo "ERROR checkout"; exit 1; }
git -C $D/mrgwt log --oneline -1 > $D/results/mrgmake2-head.txt; cat $D/results/mrgmake2-head.txt
mkdir -p $D/specs-extra; cp $D/specs-extra/*.json $D/mrgwt/bench/specs/ 2>/dev/null
ln -sfn $D/build-mrg $D/mrgwt/build-hip
echo "build start $(date +%T)"; T0=$(date +%s)
sh $D/build4.sh $D/mrgwt $D/build-mrg ON
rc=$?
[ $rc -eq 0 ] || echo "ERROR: build4.sh failed rc=$rc (configure or build)"
echo "mrgmake2 rc=$rc duration $(( $(date +%s) - T0 )) s (end $(date +%T))"
grep -E "^FAILED" $D/build-mrg/build.log | sed -E "s/^FAILED: //" | cut -c1-140 | sort -u | head -40 > $D/results/mrgmake2-failed-targets.txt; echo "failed targets: $(wc -l < $D/results/mrgmake2-failed-targets.txt)"; cat $D/results/mrgmake2-failed-targets.txt
ls -l --time-style=+%F_%T $D/build-mrg/strata | cut -c1-120
[ $rc -eq 0 ] || exit 1
[ -x $D/build-mrg/strata ] || { echo "ERROR: build-mrg/strata does not exist after the build"; exit 1; }
exit 0
