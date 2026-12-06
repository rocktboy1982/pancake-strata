#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D || exit 1
date
grep -n "pf27cmp" run.log | tail -3
tail -n 3 run.log | cut -c1-120
ls state | grep -c pf27cmp
grep -n '^nbtrnqg\|^nbtrntg\|^pf27cmpo\|^nbmemfix-cmpo' stages.txt | cut -d'|' -f1
ls state | tail -n 5
