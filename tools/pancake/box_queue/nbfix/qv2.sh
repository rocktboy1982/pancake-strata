#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
grep -n -E '^(started|RD_PROOF|RT_PROOF|RD_DONE|hipBLASLt table)|hipBLASLt table lines' out/gp-q20-qg.log | cut -c1-200
echo ---; cat results/gp-q20-qg-proof.txt 2>/dev/null | cut -c1-200 | head -12
echo ---; ls -l --time-style=+%T results/gp-q20-qg-summary.txt results/gp-q20-qg.rc
