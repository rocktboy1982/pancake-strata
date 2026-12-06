#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
for d in p24wt d24wt mrgwt q20wt wt hbatwt devwt specs-extra flagsin hl q20 q20build inkling; do
  for p in $D/$d/bench/specs $D/$d; do [ -d "$p" ] && ls "$p" 2>/dev/null | grep -E '^(1176|14[0-9][0-9]|11[7-9][0-9]|15[0-9][0-9])-' | sed "s#^#$d: #"; done
done | sort -u | head -40
echo "== stage names used"; cut -d'|' -f1 $D/stages.txt | grep -E '^(dm|tfa|hyb|acc)' 
echo "== markers"; ls $D/state | grep -E '^(dm|tfa)'
echo "== tune-dm / tfa-at"; ls -d $D/tune-dm $D/tfa-at 2>&1
echo "== ink chain2 unpark"; sed -n 1,25p $D/inkling/chain2/ink_unpark.sh | cut -c1-220
echo "== hddpark for park2"; sed -n 1,20p $D/q20/hddpark.sh | cut -c1-220
