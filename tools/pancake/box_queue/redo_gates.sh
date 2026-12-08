#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
ls $D/state | grep -E 'qg700|tg700'
rm -f $D/state/qg700.done $D/state/tg700.done
echo "after:"; ls $D/state | grep -E 'qg700|tg700'
grep -E '^(qg700|tg700|s701|s702)\|' $D/stages.txt | cut -c1-110
grep -E 'START|END' $D/run.log | tail -3 | cut -c1-60
