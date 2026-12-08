#!/bin/sh
# orphans of the interrupted (void, 10.0 env) gp-q20-tg run: kill by exact pid (tree: children first)
for p in $(ps -eo pid,ppid | awk '$2==1141679 {print $1}'); do kill -TERM $p 2>/dev/null && echo "term child $p"; done
kill -TERM 1141679 2>/dev/null && echo "term 1141679"
kill -TERM 1141678 2>/dev/null && echo "term 1141678"
sleep 8
ps -eo pid,ppid,etime,args | grep -E ' (1141678|1141679) ' | grep -v grep | cut -c1-100
ps -eo pid,args | grep -E 'build-pos27-102/[s]trata' | head -3 | cut -c1-120
