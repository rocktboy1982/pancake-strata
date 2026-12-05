#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
sed -n '/^summary/,$p' results/kvw-c-q6.stdout | cut -c1-200 | head -44
