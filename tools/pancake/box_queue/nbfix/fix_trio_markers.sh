#!/bin/sh
# rename the two false-failure markers of the trio (abtest argument error: --outlier robust is for --tier confirm) so the waiter reruns them; kept, not deleted
D=/home/dan/clone-of-d/pancake-box/leads-test
for s in nbtrio-iq2xs nbtrio-iq3s; do
  [ -e $D/state/$s.failed ] && mv $D/state/$s.failed $D/state/$s.failed.screen-outlier-arg-bug-20261205 && echo "renamed $s"
done
sh -n $D/nb102/nb_trio.sh && sh -n $D/nb/nb_trio.sh && echo trio_sh_ok
grep -c -- '--outlier' $D/nb102/nb_trio.sh $D/nb/nb_trio.sh
grep -E 'START|END|FAIL' $D/run.log | tail -2 | cut -c1-110
