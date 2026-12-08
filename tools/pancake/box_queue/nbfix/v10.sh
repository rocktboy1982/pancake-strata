#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
sed -n '/^summary/,$p' results/nbtrio-iq2xs.stdout | cut -c1-200 | head -48
tail -n 8 out/nbtrio-iq2xs.log | cut -c1-200
