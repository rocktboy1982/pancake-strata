#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
date +%T; grep -E 'START|END|FAIL' run.log | tail -3 | cut -c1-100
ls -d hl/stages.lock 2>&1 | head -1
python3 pf/qinstall.py --help 2>&1 | head -30 | cut -c1-200
echo ---; sed -n 1,25p hl/pfg27_undo.sh | cut -c1-200
echo ---; cut -c1-100 hl/pfg27.txt
echo ---; grep -n -E '^(nbkvw-c-orn|pf27cfo|pf27klo|pf27cf64|pf27cfq|pf27klq|pf27tgo|pf27tgq|nbq36mv|nbtrntg|nbmemfix-tlg1|pfnoise2-ft-iq3s|pfnoise-ft-q4)\|' stages.txt | cut -c1-60
