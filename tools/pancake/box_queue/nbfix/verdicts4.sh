#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
for s in nbtrio-iq2xs nbtpscreen nbkvw-c-q6 nbkvw-c-orn; do echo "##### $s"; tail -n 7 out/$s.log | cut -c1-240; done
echo "##### kvw-g-q4 verdict"; f=$(ls -t results/nbkvw-g-q4*.stdout results/kvw-g-q4*.stdout 2>/dev/null | head -1); echo $f; grep -E 'VERDICT|verdict|PASS|FAIL|agree|needle|identical' $f 2>/dev/null | tail -12 | cut -c1-230
tail -n 5 out/nbkvw-g-q4.log | cut -c1-230
echo "##### tl-iq2-tgh"; tail -n 8 out/nbtl-iq2-tgh.log | cut -c1-240
