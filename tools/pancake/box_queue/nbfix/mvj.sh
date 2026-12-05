#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
for f in $D/results/nbtrio-iq2xs.jsonl; do [ -e $f ] && mv $f $f.partial-0902 && echo "moved $f"; done
date +%T; grep -E 'START|END|FAIL|INTERRUPT' $D/run.log | tail -2 | cut -c1-100
