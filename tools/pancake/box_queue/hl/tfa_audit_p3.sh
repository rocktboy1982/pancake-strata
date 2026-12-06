#!/bin/sh
# read-only: grep small source dirs for log texts used by the proof regexes
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/p24wt/engine/src || exit 1
for p in 'resident RAM mode' 'STRATA_ADAPT_COST_GUARD=' 'adaptive overlap' 'STRATA_RAM_KEEP_GIB'; do echo "== $p"; grep -rn -F "$p" core program 2>/dev/null | cut -c1-280 | head -4; done
