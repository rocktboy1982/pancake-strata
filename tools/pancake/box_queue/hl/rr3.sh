#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
date +%T; grep -E 'START|END|FAIL' run.log | tail -2 | cut -c1-100
ls pf27/specs 2>&1 | head -20
for f in pf27/specs/*1916* pf27/specs/*1917* pf27/specs/*1912* pf27/specs/*1915*; do [ -f "$f" ] && { echo "== $f"; grep -o -E '"proof[^]]*\]|"proofs?"[^}]*' "$f" | head -6 | cut -c1-260; }; done
grep -E 'pf27cmp' stages.txt | cut -c1-160
