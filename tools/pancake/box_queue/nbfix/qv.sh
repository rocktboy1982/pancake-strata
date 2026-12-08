#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
grep -E 'END|FAIL' run.log | tail -4 | cut -c1-120
echo "#### qg summary"; cut -c1-220 results/gp-q20-qg-summary.txt | head -40
echo "#### verdicts"; for f in results/gp-q20-qg-ecap*.verdict.txt; do echo "-- $f"; tail -n 12 $f | cut -c1-200; done
echo "#### tg"; tail -n 25 results/gp-q20-tg.stdout 2>/dev/null | cut -c1-200
echo "#### proof"; grep -E 'RD_PROOF|RT_PROOF' out/gp-q20-qg.log out/gp-q20-tg.log | tail -4 | cut -c1-200
