#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
tail -n 18 results/gp-q20-tgh.stdout | cut -c1-210
grep -E 'RD_PROOF|RT_PROOF' out/gp-q20-tgh.log | tail -2 | cut -c1-160
grep -E 'py102|RD_PROOF|RT_PROOF' out/gp-q20-qg.log | tail -3 | cut -c1-160
