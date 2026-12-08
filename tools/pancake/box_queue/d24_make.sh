#!/bin/sh
# d24make.sh: worktree d24wt of dev24 (bundle dev24.bundle = upstream v0.2.24 + the positives port + the dev-only delta), symlink build-hip -> build-d24, full build with tests ON
# (build4.sh flags = the recipe's plus the box's HIP flags: HIP gfx1100 Release, STRATA_BUILD_TESTS=ON, STRATA_BUILD_CONVERSATION_TESTS=ON).
# Needs on the box: $D/dev24.bundle (copy it there first), $D/build4.sh (as for pos4make).  Does not touch poswt / pos2wt / build-pos*.
D=/home/dan/clone-of-d/pancake-box/leads-test
# Prerequisite of the bundle: commit ac2797d7d (port/v0224 head), which the box has from port-v0224.bundle (p24make fetched it into $D/wt as refs/heads/p24head).
cd $D/wt && git cat-file -e ac2797d7d || { echo "ERROR: prerequisite ac2797d7d (port/v0224) missing: run p24make first"; exit 1; }
[ -f $D/dev24.bundle ] || { echo "ERROR: $D/dev24.bundle missing"; exit 1; }
cd $D/wt && git fetch -q -f ../dev24.bundle dev24:refs/heads/d24head || { echo "ERROR fetch"; exit 1; }
[ -d $D/d24wt ] || git worktree add -q --detach ../d24wt d24head || { echo "ERROR worktree"; exit 1; }
git -C $D/d24wt checkout -q -f --detach d24head || { echo "ERROR checkout"; exit 1; }
mkdir -p $D/results
git -C $D/d24wt log --oneline -1 > $D/results/d24make-head.txt; cat $D/results/d24make-head.txt
mkdir -p $D/specs-extra; # (no specs-extra copy: the dev24 branch carries every spec 100-1100 itself)
ln -sfn $D/build-d24 $D/d24wt/build-hip
echo "build start $(date +%T)"; T0=$(date +%s)
sh $D/build4.sh $D/d24wt $D/build-d24 ON
rc=$?
[ $rc -eq 0 ] || echo "ERROR: build4.sh failed rc=$rc (configure or build)"
echo "d24make rc=$rc duration $(( $(date +%s) - T0 )) s (end $(date +%T))"
grep -E "^FAILED" $D/build-d24/build.log | sed -E "s/^FAILED: //" | cut -c1-140 | sort -u | head -40 > $D/results/d24make-failed-targets.txt; echo "failed targets: $(wc -l < $D/results/d24make-failed-targets.txt)"; cat $D/results/d24make-failed-targets.txt
ls -l --time-style=+%F_%T $D/build-d24/strata | cut -c1-120
[ $rc -eq 0 ] || exit 1
[ -x $D/build-d24/strata ] || { echo "ERROR: build-d24/strata does not exist after the build"; exit 1; }
exit 0
