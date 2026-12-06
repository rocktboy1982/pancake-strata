#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
date +%T
ls -lt --time-style=+%T results/kvw-g-orn* out/gp-kvg-orn.log 2>/dev/null | head -3 | cut -c30-120
tail -n 4 results/kvw-g-orn.stdout 2>/dev/null | cut -c1-160
