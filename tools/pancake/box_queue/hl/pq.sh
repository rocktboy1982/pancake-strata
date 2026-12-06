#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
date +%T; grep -E 'START|END|FAIL' run.log | tail -1 | cut -c1-80
grep -v '^#' stages.txt | cut -d'|' -f1 | while read n; do [ -e state/$n.done ] || [ -e state/$n.failed ] || printf '%s ' $n; done; echo
