#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
grep -E '^nbs1-pwr\|' stages.txt | cut -c1-400
echo ---; ls s1 | head -30
echo ---; grep -n -i -E 'pwr|ABBA|REPS|BLOCKS|passes' s1/s1_run.sh | head -24 | cut -c1-200
