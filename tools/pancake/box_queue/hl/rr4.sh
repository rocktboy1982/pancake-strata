#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
grep -E 'START|END|FAIL' run.log | tail -8 | cut -c1-100
for f in pf27/specs/1916-pf27-cmp-ornith.json pf27/specs/1917-pf27-cmp-q36.json; do echo "== $f"; python3 -c "
import json,sys
d=json.load(open('$f'))
print(json.dumps(d.get('proof'),indent=0)[:900])
"; done
echo ===== trntg
ls -t results | grep -i trntg | head -6
tail -n 14 results/trntg-summary.txt 2>/dev/null | cut -c1-230
