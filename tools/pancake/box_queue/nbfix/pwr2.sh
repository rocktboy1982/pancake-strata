#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
echo "##### s1pwr.stdout"; cut -c1-230 results/s1pwr.stdout | tail -n 40
echo "##### nbs1-pwr log"; tail -n 14 out/nbs1-pwr.log | cut -c1-230
echo "##### clpass head"; grep -n -E 'no env|ERROR|REFUSED|exit|rc=' out/nbcl-pass.log | head -5 | cut -c1-200; sed -n 1,6p out/nbcl-pass.log | cut -c1-200
