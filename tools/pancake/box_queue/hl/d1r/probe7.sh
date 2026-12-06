#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D || exit 1
ls -la results/ft-q4-d1r.* results/nb/nbft-q4-d1r.* dev27wt/bench/specs/ft-q4-d1r.json results/nbft-q4-d1r.* 2>&1 | cut -c1-160
rm -f results/ft-q4-d1r.base-meta.json results/nb/nbft-q4-d1r.log dev27wt/bench/specs/ft-q4-d1r.json
rm -rf /tmp/d1rchk
ls results/ft-q4-d1r.* results/nb/nbft-q4-d1r.* 2>&1 | head -3
