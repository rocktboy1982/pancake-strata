#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
[ -e $D/state/nbtrio-iq2xs.failed ] && mv $D/state/nbtrio-iq2xs.failed $D/state/nbtrio-iq2xs.failed.jsonl-race-0903 && echo renamed
ls $D/results/nbtrio-iq2xs.jsonl 2>&1 | head -1
date +%T; grep -E 'START|END|FAIL|INTERRUPT' $D/run.log | tail -2 | cut -c1-100
