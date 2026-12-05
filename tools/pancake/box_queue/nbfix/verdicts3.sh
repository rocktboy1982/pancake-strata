#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
ls -t results/q4 2>/dev/null | head -12
for f in $(ls -t results/q4/q4base-*.summary.txt results/q4/*summary* 2>/dev/null | head -1); do echo "##### $f"; cut -c1-220 "$f" | head -70; done
