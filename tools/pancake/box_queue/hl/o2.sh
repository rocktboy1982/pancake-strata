#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
tail -n 5 out/nbq36pf27-orn2.log | cut -c1-180
ls -t results | grep -i -E 'q36pf27|q36pf' | head -6
for f in results/q36pf27-orn-report.txt results/q36pf-scr-orn.stdout results/q36pf27-orn.stdout; do [ -f $f ] && { echo "######## $f"; grep -v 'drafts accepted' $f | tail -n 40 | cut -c1-200; }; done
