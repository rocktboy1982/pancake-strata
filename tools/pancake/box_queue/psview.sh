#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
date +%T
grep -v 'hb ' $D/run.log | tail -8 | cut -c1-120
ps -eo pid,ppid,etimes,args | grep -E 'leads-ru[n]|ab[t]est|stra[t]a --serve|serve/serve[r]' | cut -c1-140
ls $D | grep PAUSE
ls $D/state | grep -E 's538|s535'
