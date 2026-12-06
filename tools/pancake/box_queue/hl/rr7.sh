#!/bin/sh
cd /home/dan/clone-of-d/pancake-box/leads-test/results
ls -l ftval1.dv.txt ftval1.summary.txt | cut -c20-120
tail -n 30 ftval1.dv.txt | cut -c1-260
echo ----; grep -E 'DRIVER_VALIDATION|ANCHOR|gain' ftval1.summary.txt | head -10 | cut -c1-260
