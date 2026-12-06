#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
ls -la hl/ftval | cut -c20-110
grep -n -E 'hl/ftval|\$D/hl|/hl/' hl/ftval/ftval_run.sh | head -20 | cut -c1-200
grep -c . hl/ftval/ftv_lines.txt; cat hl/ftval/ftv_lines.txt | cut -c1-260
