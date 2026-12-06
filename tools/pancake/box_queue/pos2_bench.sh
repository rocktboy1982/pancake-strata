#!/bin/sh
# pos2_bench.sh: build and run dflash2_small_bench (EXCLUDE_FROM_ALL) on the pos2 build: NCOLS rows must be bitwise equal
D=/home/dan/clone-of-d/pancake-box/leads-test
. $D/env-pos2.sh || exit 1
CM=/home/linuxbrew/.linuxbrew/bin/cmake
nice -n 10 $CM --build $D/build-pos2 -j8 --target dflash2_small_bench > $D/results/pos2bench-build.log 2>&1
rc=$?
echo "bench build rc=$rc"
[ $rc -eq 0 ] || { tail -5 $D/results/pos2bench-build.log; exit 1; }
B=$(find $D/build-pos2 -name dflash2_small_bench -type f | head -1)
echo "binary: $B"
timeout 600 "$B" > $D/results/pos2bench-run.log 2>&1
echo "bench run rc=$?"
tail -20 $D/results/pos2bench-run.log
exit 0
