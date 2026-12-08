#!/bin/sh
# 1) report the Q2_0 return result; 2) rename the 4 failed markers that came from the ldd-gate environment bug (kept, not deleted); 3) mark nbtlret done (the work finished rc 0 outside the waiter after the pause killed the stage); 4) remove MY pause file.
D=/home/dan/clone-of-d/pancake-box/leads-test
grep -E 'SHA|sha|OK|MISMATCH|rename|DONE|integrity' $D/results/q20ret.log | tail -8 | cut -c1-170
ls -l /home/dan/clone-of-d/Strata-data/models/Q2_0/ | cut -c1-150
for s in nbmake-up27 nbmake-pos27 nbtest nbmake-pos27-102; do
  [ -e $D/state/$s.failed ] && mv $D/state/$s.failed $D/state/$s.failed.ldd-gate-env-bug-20261205 && echo "renamed $s"
done
cat $D/results/q20ret.rc 2>/dev/null
[ "$(cat $D/results/q20ret.rc 2>/dev/null)" = 0 ] && touch $D/state/nbtlret.done && echo "nbtlret marked done"
sh -n $D/nb/nb_make.sh && echo nb_make_sh_ok
grep -c 'LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib ldd' $D/nb/nb_make.sh
