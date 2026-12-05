#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
for f in results/ft-iq2-p2.stdout results/ft-iq2-d1.stdout; do echo "== $f"; grep -E '^rep ' $f | sed -E 's/foreign CPU [^g]*//' | cut -c1-30,100-260 | head -12; done
