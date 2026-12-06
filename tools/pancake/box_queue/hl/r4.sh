#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
ls -la --time-style=+%T results | grep -E 'gp-q20-qg' | grep -v void | cut -c1-120
cat results/gp-q20-qg.spec.txt 2>/dev/null | tail -n 5 | cut -c1-240
sed -n 1,40p out/gp-q20-qg.log | grep -v -E '^(binary|runtime|tuning|worktree|ink_bin)' | head -14 | cut -c1-200
grep -n 'wbg_fail()' -A6 wbg/wbg_common.sh | head -12 | cut -c1-200
