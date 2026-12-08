#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
echo "## ftval1 log"; grep -v -E '^(  |rd_|command|original|patched|report)' out/ftval1.log | tail -n 14 | cut -c1-220
cat results/ftval1.stdout 2>/dev/null | tail -n 5 | cut -c1-220
echo "## mempol reserve"; tail -n 14 out/mempol-p2r-iq2xs.log | cut -c1-200
grep -E 'HugePages|MemAvailable' /proc/meminfo
echo "## nbtrnqg head"; tail -n 5 out/nbtrnqg.log | cut -c1-200
