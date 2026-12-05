#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
tail -n 22 out/gp-q20-qg.log | cut -c1-240
