#!/bin/sh
for p in 1141678 1141679 1142262 1142556; do ps -o pid,ppid,etime,stat,args -p $p 2>/dev/null | tail -n +2 | cut -c1-170; done
echo ---; ps -eo pid,ppid,etime,stat,args --sort=-etime | grep -E 'build-pos27|python3|wbg|abtest|strata' | grep -v grep | head -8 | cut -c1-170
