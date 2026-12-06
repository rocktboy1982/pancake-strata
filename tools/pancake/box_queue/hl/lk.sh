#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
tail -n 16 out/q2hlook.log | cut -c1-230
echo "## stdout"
f=$(ls -t results/q2h/q2hlook-*.stdout | head -1); echo $f; grep -v 'drafts accepted' $f | tail -n 40 | cut -c1-210
