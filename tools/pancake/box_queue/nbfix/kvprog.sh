#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
ls -t results | grep -i 'kvw-c-q6' | head -5
f=$(ls -t results/kvw-c-q6*.stdout 2>/dev/null | head -1); echo $f
grep -E '^rep |REGIME|SLOWLOAD|ABORT' $f 2>/dev/null | tail -6 | cut -c1-200
