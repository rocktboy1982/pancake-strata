#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
echo "##### nbtrio-iq3s summary"; sed -n '/^summary/,$p' results/nbtrio-iq3s.stdout | cut -c1-200 | head -40
echo "##### nbtrio-iq3s nb log tail"; tail -n 6 out/nbtrio-iq3s.log | cut -c1-220
