#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
for f in results/kvw-c-q6.stdout results/kvw-c-q6.log; do [ -f $f ] && { echo "== $f"; tail -n 8 $f | cut -c1-260; }; done
ls -l --time-style=+%T results/nbtrio-iq2xs.jsonl* 2>&1 | cut -c1-110
grep -c . results/nbtrio-iq2xs.jsonl 2>/dev/null
ls -lL /home/dan/clone-of-d/Strata-data/models 2>&1 | head -3 | cut -c1-110
ls -l --time-style=+%T /home/dan/clone-of-d/Strata-data/packs 2>&1 | head -8 | cut -c1-120
date +%T; grep -E 'START|END|FAIL' run.log | tail -2 | cut -c1-100
