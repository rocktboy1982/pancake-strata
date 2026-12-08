#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
sed -n '/^summary/,$p' results/tl-q20-speed.stdout | cut -c1-210 | head -60
tail -n 6 out/nbtl-q20-speed.log | cut -c1-200
