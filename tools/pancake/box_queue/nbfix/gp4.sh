#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
# wbg-gates is the OLD (12-04) gate data dir, not mine to move: restore its name
[ -e results/wbg-gates.void-10.0-1745 ] && [ ! -e results/wbg-gates ] && mv results/wbg-gates.void-10.0-1745 results/wbg-gates && echo restored wbg-gates
ls results | grep -E 'gates' | head
ls LEADS_PAUSE 2>&1 | head -1
sleep 20
grep -E 'START|END|FAIL|PAUSE|RESUME|hb' run.log | tail -3 | cut -c1-110
