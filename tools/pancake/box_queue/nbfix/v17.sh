#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
for s in ft-iq2-d1 s1r14 ft-iq2-p2; do
  f=results/$s.stdout; echo "##### $s"; [ -f $f ] || { ls results | grep -i $s | head -3; continue; }
  sed -n '/^summary/,/^generated text/p' $f | grep -v -E 'drafts accepted|^generated' | cut -c1-160 | head -30
  sed -n '/^screen verdict/,/^SCREEN_DONE/p' $f | cut -c1-190 | head -9
done
