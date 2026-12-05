#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
sh -n $D/nb102/nb_trio.sh && echo trio_sh_ok
[ -e $D/results/nbtrio-iq2xs.jsonl ] && mv $D/results/nbtrio-iq2xs.jsonl $D/results/nbtrio-iq2xs.jsonl.partial-0914 && echo moved-partial
[ -e $D/state/nbtrio-iq2xs.failed ] && mv $D/state/nbtrio-iq2xs.failed $D/state/nbtrio-iq2xs.failed.jsonl-again-0923 && echo renamed-marker
date +%T; grep -E 'START|END|FAIL' $D/run.log | tail -2 | cut -c1-100
