#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
echo "##### q4proof"; tail -n 14 out/q4proof.log | cut -c1-230
echo "##### q4base"; tail -n 22 out/q4base.log | cut -c1-230
