#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
tail -n 14 out/nbcl-pass.log | cut -c1-260
echo ---
tail -n 6 results/cl-pass-scr.stdout 2>/dev/null | cut -c1-220
