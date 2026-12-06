#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
for f in results/s1q36fl.stdout results/s1q36res.stdout results/q36pf-scr-orn.stdout; do echo "## $f"; tail -n 4 $f 2>/dev/null | cut -c1-260; done
echo "## logs: lines before RD report"; grep -n -E '^(ERROR|usage|s1q36|S1_DONE|Q36PF|SCREEN)' out/nbs1-q36fl.log out/nbq36pf27-orn.log | head -8 | cut -c1-240
echo "## nbq36pf log head"; sed -n 1,12p out/nbq36pf27-orn.log | cut -c1-200
