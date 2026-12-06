#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
awk '$1=="2026-12-06" && $2>="03:44:00"' run.log | grep -E ' (START|END|FAIL) ' | cut -c1-110
df -h /home/dan/clone-of-d | tail -1 | tr -s ' ' | cut -d' ' -f4
