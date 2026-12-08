#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
f=$D/trimspec.py
cp -p $f $f.crlf-bak && tr -d '\r' < $f.crlf-bak > $f.tmp && mv $f.tmp $f && python3 -m py_compile $f && echo "fixed $f CR=$(tr -cd '\r' < $f | wc -c)"
cd $D; L=$(grep -v '^#' stages.txt | tail -1 | cut -d'|' -f1); python3 pf/install_speedup.py --expect-last $L --dry-run 2>&1 | grep -E 'PF +FAIL|REFUSED|DRY|ok:|running' | cut -c1-220 | head -12
