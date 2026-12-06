#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
grep -n -E '1913|orn.*conf|pf27oc|pf27or' stages.txt | cut -c1-120
ls -t stages.txt.bak-* | head -4
for n in nbs1-q36fl nbs1-q36res pfnoise-ft-iq2xs pfnoise-ft-q36q4 nbq36pf27-orn; do echo "## $n"; tail -n 3 out/$n.log | cut -c1-200; done
