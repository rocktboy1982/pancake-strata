#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
ls -l --time-style=+%T results | grep -i -E 'cl-pass|clpass|pass-scr' | head -8 | cut -c1-110
ps -eo pid,etime,args | grep -E 'cl_run|abtest' | grep -v grep | head -3 | cut -c1-130
tail -n 5 out/nbcl-pass.log | cut -c1-200
