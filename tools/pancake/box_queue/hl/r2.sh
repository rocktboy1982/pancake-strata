#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
awk '/^started=2026-12-05 20:18/{f=1} f' out/gp-q20-qg.log | grep -n -i -E 'exist|refus|never|error|fail|DONE' | head -6 | cut -c1-220
ls -d results/gp-q20-qg* 2>/dev/null | head
