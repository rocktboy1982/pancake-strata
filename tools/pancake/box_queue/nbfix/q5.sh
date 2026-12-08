#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
grep -E 'END|FAIL' run.log | grep -E 'qg|park' | tail -3 | cut -c1-120
cut -c1-230 results/gp-q20-qg-summary.txt
awk '/^started=2026-12-05 19:09/{f=1} f' out/gp-q20-qg.log | grep -E 'py102|RD_PROOF|RT_PROOF|hipBLASLt table' | cut -c1-170
ls state | grep qg
