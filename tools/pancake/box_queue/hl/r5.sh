#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
ls results | grep -E 'kvw-g-q6' | head -4
f=$(ls -t results/kvw-g-q6*.stdout 2>/dev/null | head -1); echo $f
tail -n 30 $f | cut -c1-200
grep -E 'RD_PROOF|RT_PROOF' out/gp-kvg-q6.log | tail -2 | cut -c1-150
