#!/bin/sh
# devbuild.sh: worktree of origin/dev (bundle dev.bundle), extra spec files, symlink build-hip -> build-dev, full build with tests ON (build4.sh flags = the recipe's plus the box's HIP flags)
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/wt && git fetch -q -f ../dev.bundle origin/dev:refs/heads/devhead || { echo "ERROR fetch"; exit 1; }
[ -d $D/devwt ] || git worktree add -q --detach ../devwt devhead || { echo "ERROR worktree"; exit 1; }
git -C $D/devwt checkout -q -f --detach devhead || { echo "ERROR checkout"; exit 1; }
git -C $D/devwt log --oneline -1 > $D/results/devbuild-head.txt; cat $D/results/devbuild-head.txt
mkdir -p $D/specs-extra; cp $D/specs-extra/*.json $D/devwt/bench/specs/ 2>/dev/null
ln -sfn $D/build-dev $D/devwt/build-hip
echo "build start $(date +%T)"; T0=$(date +%s)
sh $D/build4.sh $D/devwt $D/build-dev ON
rc=$?
[ $rc -eq 0 ] || echo "ERROR: build4.sh failed rc=$rc (configure or build)"
echo "devbuild rc=$rc duration $(( $(date +%s) - T0 )) s (end $(date +%T))"
grep -E "^FAILED" $D/build-dev/build.log | sed -E "s/^FAILED: //" | cut -c1-140 | sort -u | head -40 > $D/results/devbuild-failed-targets.txt; echo "failed targets: $(wc -l < $D/results/devbuild-failed-targets.txt)"; cat $D/results/devbuild-failed-targets.txt
ls -l --time-style=+%F_%T $D/build-dev/strata | cut -c1-120
[ $rc -eq 0 ] || exit 1
[ -x $D/build-dev/strata ] || { echo "ERROR: build-dev/strata does not exist after the build"; exit 1; }
exit 0
