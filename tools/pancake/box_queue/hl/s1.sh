#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
tail -n 5 out/nbs1-q36fl2.log | cut -c1-170
ls -t results | grep -E 's1q36fl' | head -5
f=results/s1q36fl.stdout; grep -v 'drafts accepted' $f | sed -n '/summary/,$p' | cut -c1-200 | head -60
ls results/s1q36fl*summary* results/s1q36fl*verdict* 2>/dev/null
for g in results/s1q36fl.pfverdict.txt results/s1q36fl-summary.txt; do [ -f $g ] && { echo "## $g"; head -n 30 $g | cut -c1-200; }; done
