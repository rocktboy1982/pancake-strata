#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
touch $D/state/qg700.go
ls -l $D/state/qg700.go
grep -E 'START|END' $D/run.log | tail -4 | cut -c1-60
