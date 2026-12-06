#!/bin/sh
# move the old s1pwr result files aside (kept; nothing deleted) so s1_pwr.sh can write a second independent ABBA. s1_pwr.sh refuses when results/s1pwrA1.jsonl has content; rd_run only moves results named <LABEL>.*.
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/results
T=rd-old/s1pwr-$(date +%Y%m%d-%H%M%S)
mkdir -p $T
n=0
for f in s1pwrA1* s1pwrA2* s1pwrB1* s1pwrB2* s1pwr.* s1pwr-*; do
  [ -e "$f" ] || continue
  mv "$f" $T/ && n=$((n+1))
done
echo "MVPWR moved $n entries to results/$T"
exit 0
