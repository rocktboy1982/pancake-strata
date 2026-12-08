#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
grep -E 'START|END|FAIL' run.log | tail -8 | cut -c1-100
ls -t results | grep -i ftval2 | head -5
grep -h -E 'DRIVER_VALIDATION|ANCHOR|anchor' results/ftval2*summary* results/ftval2*txt 2>/dev/null | head -8 | cut -c1-260
