#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
find $D -maxdepth 4 -name 'trimspec.py' 2>/dev/null | head -8 | while read f; do n=$(tr -cd '\r' < $f | wc -c); echo "$f CR=$n"; done
grep -E 'START|END|FAIL' $D/run.log | tail -3 | cut -c1-100
