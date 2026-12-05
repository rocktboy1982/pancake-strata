#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
# pending stage lines (no marker) -> scripts they mention -> default env files
grep -v '^#' stages.txt | while IFS='|' read n q c; do
  [ -e state/$n.done ] && continue; [ -e state/$n.failed ] && continue
  for s in $(echo "$c" | tr ' ' '\n' | grep -E '\.sh$'); do
    [ -f "$s" ] || continue
    hit=$(grep -h -o -E 'env-(p24|dev27|pos27|dmwt|up27|mrg|hl)[A-Za-z0-9-]*\.sh' "$s" | sort -u | tr '\n' ' ')
    [ -n "$hit" ] && echo "$n: $(basename $s): $hit"
  done
done | sort -u | head -60 | cut -c1-170
