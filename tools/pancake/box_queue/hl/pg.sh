#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
date +%T
grep -E 'START|END' run.log | tail -1 | cut -c1-70
tot=0; done=0; fail=0; pend=0
for n in $(grep -v '^#' stages.txt | cut -d'|' -f1); do tot=$((tot+1)); if [ -e state/$n.done ]; then done=$((done+1)); elif [ -e state/$n.failed ]; then fail=$((fail+1)); else pend=$((pend+1)); fi; done
echo "total=$tot done=$done failed=$fail pending=$pend"
# gp / flag program / new-base pending by prefix
for p in gp- nbft- pfnoise pfseed nbs1 nbkn nbtrn nbgdn nbkvw nbq36 q4d nbpos nbink nbft-ink; do c=0; for n in $(grep -v '^#' stages.txt | cut -d'|' -f1 | grep "^$p"); do [ -e state/$n.done ] || [ -e state/$n.failed ] || c=$((c+1)); done; echo "pending $p: $c"; done
