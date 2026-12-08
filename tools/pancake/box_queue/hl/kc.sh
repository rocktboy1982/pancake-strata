#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
grep -v 'drafts accepted' results/kvw-c-orn.stdout | sed -n '/^summary/,$p' | cut -c1-210 | head -50
tail -n 5 out/nbkvw-c-orn.log | cut -c1-180
