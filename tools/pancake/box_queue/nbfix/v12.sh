#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
ls results | grep -i 'ft-iq2-l1' | head -4
f=$(ls -t results/ft-iq2-l1*.stdout results/nbft-iq2-l1*.stdout 2>/dev/null | head -1); echo $f
sed -n '/^summary/,$p' $f | cut -c1-200 | head -40
tail -n 6 out/nbft-iq2-l1.log | cut -c1-200
