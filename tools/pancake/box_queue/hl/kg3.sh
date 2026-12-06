#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
touch LEADS_PAUSE; sleep 20
grep -E 'INTERRUPT|PAUSED' run.log | tail -2 | cut -c1-100
ps -eo pid,ppid,etime,args | grep -E 'q36kv_gate|build-pos27-102/[s]trata' | grep -v grep | cut -c1-150
