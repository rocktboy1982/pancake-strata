#!/bin/sh
# READ-ONLY git/state report
D=/home/dan/clone-of-d/pancake-box/leads-test
for w in wt p24wt; do
 echo "=== $w"; git -C $D/$w rev-parse HEAD; git -C $D/$w log --oneline -8 | cut -c1-150
 echo "--- branches"; git -C $D/$w branch -a -vv 2>&1 | cut -c1-170 | head -40
 echo "--- status (tracked only)"; git -C $D/$w status --short -uno | head
 echo "--- remotes"; git -C $D/$w remote -v | head -4
done
echo "=== wt: have PC commits?"
for c in 3912ec74a a0e7ee983 3dd3696d0 9720f6e22 6545cfef1 ac2797d7d 421dc8af3b2 a36a9ceead1; do printf "$c wt:"; git -C $D/wt cat-file -t $c 2>&1 | head -1; printf "  p24wt:"; git -C $D/p24wt cat-file -t $c 2>&1|head -1; done
echo "=== worktree list"; git -C $D/wt worktree list | cut -c1-160
echo "=== p24wt dup block"; sed -n 376,392p $D/p24wt/engine/CMakeLists.txt
echo "=== prev heads"; cat $D/results/ink/inkport1-prev-head.txt; cat $D/results/ink/ink_bin.sha256
ls -l --time-style=+%F_%T $D/build-p24/src/inkling2/ | cut -c1-160
sha256sum $D/build-p24/src/inkling2/strata-inkling.before-port1 $D/build-p24/src/inkling2/strata-inkling 2>&1
echo "=== bundles"
for b in ink-port1 ink-port1-box ink-fuse ink-r2; do echo "-- $b"; git -C $D/wt bundle list-heads $D/inkling/$b.bundle 2>&1 | head -3; git -C $D/wt bundle verify $D/inkling/$b.bundle 2>&1 | tail -3; done
ls -l --time-style=+%F_%T $D/inkling/*.bundle
echo "=== stages tail"; cat $D/stages.txt 2>/dev/null | cut -c1-200 | tail -40; ls $D | head -0
echo "=== disk"; df -h $D | tail -1; nproc; free -g | head -2
echo "=== cmakecache"; grep -E "^(CMAKE_HOME_DIRECTORY|STRATA_BUILD_INKLING|STRATA_ENABLE_HIP|CMAKE_HIP_ARCHITECTURES|CMAKE_BUILD_TYPE|CMAKE_GENERATOR|CMAKE_HIP_COMPILER|CMAKE_PREFIX_PATH|CMAKE_CXX_COMPILER)[:=]" $D/build-p24/CMakeCache.txt
