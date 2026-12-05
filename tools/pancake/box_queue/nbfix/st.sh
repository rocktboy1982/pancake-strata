#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
date +%T
grep -E 'START|END|FAIL|INTERRUPT' run.log | tail -4 | cut -c1-110
n=$(grep -E ' START ' run.log | tail -1 | awk '{print $4}'); echo "current=$n"
tail -n 4 out/$n.log 2>/dev/null | cut -c1-220
