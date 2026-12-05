#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
ls results | grep -i -E 'kvw-kl-q4|kl-q4' | head -5
f=$(ls -t results/kvw-kl-q4*.stdout 2>/dev/null | head -1); echo $f
tail -n 40 $f 2>/dev/null | cut -c1-220
tail -n 5 out/gp-kvl-q4.log | cut -c1-200
