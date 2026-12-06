#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
echo "## qg log tail"; tail -n 6 out/gp-q20-qg.log | cut -c1-220
echo "## kvl-q6"; sed -n '/== summary/,$p' results/kvw-kl-q6.stdout 2>/dev/null | cut -c1-200 | head -14
ls results | grep -E 'kl-q6|klq6' | head -3
grep -E 'RD_PROOF|RT_PROOF' out/gp-kvl-q6.log | tail -2 | cut -c1-150
