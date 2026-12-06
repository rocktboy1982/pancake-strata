#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/results
echo "######## s1q36res"; grep -v 'drafts accepted' s1q36res.stdout | sed -n '/^summary/,$p' | cut -c1-200 | head -40
head -n 12 s1q36res.pfverdict.txt 2>/dev/null | cut -c1-200
echo "######## ft-q36-d1b"; cat ft-q36-d1b.summary.txt | cut -c1-230 | head -24
cat ft-q36-d1b.pfverdict.txt | cut -c1-200 | head -12
