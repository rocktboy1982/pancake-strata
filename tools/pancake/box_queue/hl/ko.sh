#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
grep -E 'END|FAIL' run.log | tail -2 | cut -c1-100
f=results/kvw-g-orn-l.stdout; echo $f
sed -n '/== summary/,$p' $f | cut -c1-210 | head -14
grep -E 'RD_PROOF|RT_PROOF' out/gp-kvg-orn-l.log | tail -2 | cut -c1-140
echo "## ffgap"; tail -n 8 hl/ffgap.log | cut -c1-170
