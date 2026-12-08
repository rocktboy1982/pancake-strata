#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
grep -E 'END|FAIL' run.log | grep -E 'qg2|mf-d' | cut -c1-110
echo "## summary"; cut -c1-230 results/gp-q20-qg2-summary.txt
echo "## proof"; awk '/^started=2026-12-05 21:09/{f=1} f' out/gp-q20-qg2.log | grep -E 'hipBLASLt table|RD_PROOF|RT_PROOF|RD_DONE' | cut -c1-180
