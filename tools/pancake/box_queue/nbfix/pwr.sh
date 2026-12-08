#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
echo "##### pwr"; ls results | grep -i -E 's1pwr|pwr' | head -6
f=$(ls -t results/s1pwr*.stdout results/s1-pwr*.stdout 2>/dev/null | head -1); echo $f
sed -n '/^summary/,$p' $f 2>/dev/null | grep -v 'drafts accepted' | cut -c1-190 | head -50
echo "##### clpass"; tail -n 6 out/nbcl-pass.log | cut -c1-230
