#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
n=0; until mkdir hl/stages.lock 2>/dev/null; do n=$((n+1)); [ $n -gt 20 ] && { echo "lock busy"; exit 3; }; sleep 15; done
trap 'rmdir hl/stages.lock' EXIT
python3 hl/hold_dg.py
wc -l < stages.txt
grep -v '^#' stages.txt | cut -d'|' -f1 | while read n; do [ -e state/$n.done ] || [ -e state/$n.failed ] || printf '%s ' $n; done; echo
