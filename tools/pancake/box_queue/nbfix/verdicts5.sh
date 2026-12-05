#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
echo "##### kvw-c-q6 head"; head -n 12 out/nbkvw-c-q6.log | cut -c1-230
echo "##### tpscreen summary"; f=results/tpscreen.stdout; [ -f $f ] && sed -n '/^summary/,$p' $f | cut -c1-200 | head -34
echo "##### tpscreen log"; grep -E 'verdict|VERDICT|parity|KL|FAIL|rc=' out/nbtpscreen.log | tail -8 | cut -c1-220
echo "##### tl-iq2-tgh verdict"; ls -t results | grep -E 'tl-iq2-tgh|tgh' | head -4; f=$(ls -t results/tl-iq2-tgh*.stdout results/tl_iq2*.stdout 2>/dev/null | head -1); echo $f; grep -E 'VERDICT|verdict|PASS|FAIL|margin|interval|pass rate|score' $f 2>/dev/null | tail -12 | cut -c1-230
