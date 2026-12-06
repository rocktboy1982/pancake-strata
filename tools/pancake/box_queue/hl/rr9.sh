#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/results
ls -t | grep -i -E 'posink|ink-smoke|inksmoke' | head -8
f=$(ls -t *posinksmoke*summary* *posinksmoke*verdict* *posinksmoke*.txt 2>/dev/null | head -1); echo "FILE $f"
[ -n "$f" ] && tail -n 40 "$f" | cut -c1-240
tail -n 25 $D/out/nbposinksmoke.log | cut -c1-240
