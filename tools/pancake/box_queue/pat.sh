#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
grep '^PAT=' $D/leads-run.v3.sh | cut -c1-600
grep -E 'INTERRUPT|START s752|s752' $D/run.log | tail -5 | cut -c1-120
ls $D/state | grep -E 's752|qg535'; ls $D | grep PAUSE
ps -eo pid,etimes,args | grep -E 'replay_tur[n]s|leads-ru[n]' | cut -c1-140
