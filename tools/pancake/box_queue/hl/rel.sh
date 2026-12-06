#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
date +%T
sh hl/ft/mem_policy.sh release 2>&1 | tail -n 4 | cut -c1-160
grep -E 'HugePages_(Total|Free)|MemAvailable' /proc/meminfo
sleep 20
ps -eo pid,etime,rss,args | grep -E 'build-dev27-102/[s]trata' | head -2 | cut -c1-120
tail -n 4 results/trnqg.stdout | cut -c1-180
