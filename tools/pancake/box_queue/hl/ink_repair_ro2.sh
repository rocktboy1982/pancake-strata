#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
echo "== ninja log inkling entries (ms)"; awk 'NR>1 && $4 ~ /inkling2/ {printf "%d ms  %s\n", $2-$1, $4}' $D/build-p24/.ninja_log | sort -rn | head -12
echo "== STRATA opts of build-p24"; grep -E "^STRATA_[A-Za-z0-9_]+:(BOOL|STRING)=" $D/build-p24/CMakeCache.txt | head -60
grep -E "^CMAKE_(CXX|HIP)_FLAGS_RELEASE:" $D/build-p24/CMakeCache.txt; grep -E "^(hip_DIR|hipblaslt_DIR|CMAKE_MAKE_PROGRAM):" $D/build-p24/CMakeCache.txt
echo "== sizes"; du -sh $D/build-p24 $D/p24wt $D/wt 2>/dev/null; ls $D/bin 2>&1 | head
echo "== shallow?"; git -C $D/wt rev-parse --is-shallow-repository; git -C $D/wt count-objects -vH | grep size-pack
echo "== which CMake targets for inkling2"; grep -n "add_executable\|add_test" $D/p24wt/engine/src/inkling2/CMakeLists.txt | head -20
echo "== ps"; ps -eo pid,etimes,cmd --sort=start_time | grep -v "ps -eo" | tail -8 | cut -c1-200
echo "== state"; ls $D/state | head -30; cat $D/state/*current* 2>/dev/null | head
ls -d $D/results/ink/* | head -60
ls $D/*.failed $D/state/*failed* 2>/dev/null | head -20
