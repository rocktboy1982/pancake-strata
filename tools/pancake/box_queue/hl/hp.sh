#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
date +%T; grep -E 'HugePages_(Total|Free|Rsvd)|MemAvailable' /proc/meminfo
ls -t results | grep -i -E 'trnqg|trn-qg|tlq' | head -4
f=$(ls -t results/*trnqg*.stdout results/trn*qg*.stdout 2>/dev/null | head -1); echo "$f"; tail -n 12 $f 2>/dev/null | cut -c1-200
for l in results/trnqg/*engine.log results/*trnqg*/*.log; do [ -f "$l" ] && { echo "## $l"; grep -i -E 'huge|hugetlb|2 MiB|arena' $l | head -5 | cut -c1-200; }; done 2>/dev/null | head -20
