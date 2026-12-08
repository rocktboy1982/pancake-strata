#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
date +%T; grep -E 'START|END|FAIL' run.log | tail -4 | cut -c1-120
ls state/nbtrnqg* state/nbmemfix-tlg2* 2>&1 | head
ls -t results | grep -i -E 'trnqg|tlg' | head -8
f=$(ls -t results/*trnqg*summary* results/*trnqg*verdict* 2>/dev/null | head -1); echo "FILE $f"; [ -n "$f" ] && tail -n 40 "$f" | cut -c1-200
tail -n 30 out/nbtrnqg.log | cut -c1-200
