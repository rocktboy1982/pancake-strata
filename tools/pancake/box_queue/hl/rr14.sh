#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/results
echo "== ftval3.dv.txt"; cat ftval3.dv.txt | cut -c1-330 | head -40
echo "== kn27rb2"; ls -t | grep -i kn27 | head -6
f=$(ls -t *kn27rb2*summary* *kn27rb2*txt 2>/dev/null | head -1); echo "FILE $f"; [ -n "$f" ] && tail -n 20 "$f" | cut -c1-250
tail -n 12 $D/out/kn27rb2.log | cut -c1-250
