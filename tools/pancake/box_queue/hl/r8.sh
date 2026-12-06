#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
grep -E 'END|FAIL' run.log | tail -2 | cut -c1-100
f=$(ls -t results/kvw-kl-orn*.stdout 2>/dev/null | head -1); echo $f
sed -n '/== summary/,$p' $f | cut -c1-200 | head -12
grep -E 'RD_PROOF|RT_PROOF' out/gp-kvl-orn.log | tail -2 | cut -c1-150
df -h /home/dan/clone-of-d | tail -1 | tr -s ' ' | cut -d' ' -f4
