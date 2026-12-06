#!/bin/sh
cd /home/dan/clone-of-d/pancake-box/leads-test/dev27wt/tools/pancake || exit 1
grep -n "compare" abtest.py | cut -c1-180 | head -40
echo ===
grep -n "arms\[0\]\|list(arms)\|first arm\|base_arm\|\"base\"\|'base'" abtest.py | cut -c1-180 | head -40
