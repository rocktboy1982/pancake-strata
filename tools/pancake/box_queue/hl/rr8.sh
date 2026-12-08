#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
date +%T
grep -E 'START|END|FAIL' run.log | tail -3 | cut -c1-100
python3 hl/ft/memab.py $D/results --cut '2026-12-06 11:25:40' 2>&1 | tail -n 30 | cut -c1-220
