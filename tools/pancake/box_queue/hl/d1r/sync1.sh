#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/pf27 || exit 1
# refuse when pf27cmpo / pf27cmpq started
if grep -q " START pf27cmp" $D/run.log; then echo "pf27cmp stage already started: NOT touching pf_cmp.py"; exit 3; fi
[ -f pf_cmp.py.bak-bs1206 ] && { echo "backup exists"; exit 4; }
cp -p pf_cmp.py pf_cmp.py.bak-bs1206 && echo backed-up
