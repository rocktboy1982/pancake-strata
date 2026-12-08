#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
date +%T
grep -E 'START|END|FAIL' $D/run.log | tail -6 | cut -c1-80
ls $D/state | grep -E 's752|s535b'
echo "== s752 stdout"; head -20 $D/results/s752.stdout 2>&1 | cut -c1-200
echo "== out"; tail -5 $D/out/s752.log 2>&1 | cut -c1-200
