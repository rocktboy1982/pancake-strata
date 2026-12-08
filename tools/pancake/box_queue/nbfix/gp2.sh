#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
sleep 20
grep -E 'START|END|FAIL|PAUSE|INTERRUPT' run.log | tail -4 | cut -c1-110
ps -eo etime,args | grep -E '[w]bg_t' | head -2 | cut -c1-60
ls state | grep gp-q20
ls -d results/wbg-q20* results/gp-q20* 2>/dev/null | head
