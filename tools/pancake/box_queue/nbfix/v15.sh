#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
for s in s1combine s1ecapmr; do
  f=results/$s.stdout; echo "##### $s"; [ -f $f ] || { ls results | grep -i $s | head -3; continue; }
  sed -n '/^summary/,/^generated text/p' $f | grep -v 'drafts accepted' | cut -c1-170 | head -24
  sed -n '/^screen verdict/,$p' $f | cut -c1-200 | head -8
done
