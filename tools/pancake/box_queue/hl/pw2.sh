#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
ls -la --time-style=+%T results/q2h | tail -n 12 | cut -c20-140
f=$(ls -t results/q2h/q2hpwr-*.stdout | head -1); echo "## $f"; wc -l $f
grep -v -E 'drafts accepted' $f | tail -n 45 | cut -c1-200
