#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
date +%T; df -h /home/dan/clone-of-d | tail -1 | tr -s ' ' | cut -d' ' -f4
grep -E 'START|END' run.log | tail -1 | cut -c1-80
echo PENDING
grep -v '^#' stages.txt | cut -d'|' -f1 | while read n; do [ -e state/$n.done ] || [ -e state/$n.failed ] || echo $n; done | tr '\n' ' '
echo; echo HELD; cut -d'|' -f1 stages.held.txt 2>/dev/null | tr '\n' ' '
