#!/bin/sh
# bench_any.sh ENVSH BUILDDIR TAG: build and run dflash2_small_bench on an existing build dir (EXCLUDE_FROM_ALL target)
D=/home/dan/clone-of-d/pancake-box/leads-test
ENVSH=$1; BD=$2; TAG=$3
. $D/$ENVSH || exit 1
CM=/home/linuxbrew/.linuxbrew/bin/cmake
nice -n 10 $CM --build $D/$BD -j8 --target dflash2_small_bench > $D/results/bench-$TAG-build.log 2>&1
rc=$?; echo "bench build rc=$rc"
[ $rc -eq 0 ] || { tail -5 $D/results/bench-$TAG-build.log; exit 1; }
B=$(find $D/$BD -name dflash2_small_bench -type f | head -1); echo "binary: $B"
timeout 600 "$B" > $D/results/bench-$TAG-run.log 2>&1
echo "bench run rc=$?"; tail -20 $D/results/bench-$TAG-run.log
exit 0
