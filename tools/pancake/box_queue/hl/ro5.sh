D=/home/dan/clone-of-d/pancake-box/leads-test
grep -n "nbtrio\|nbtest" $D/stages.txt | cut -c1-260 | head -12
ls $D/results/nb | grep -E "nbtest|nbmake-pos27-102|nbmake-up27" | head -20
ls $D/results | grep -E "^nbmake-(pos27|up27|dev27)" | head
cat $D/results/nbmake-pos27.rc $D/results/nbmake-pos27-102.rc $D/results/nbmake-up27-102.rc 2>&1
ls -ld $D/build-pos27/CMakeCache.txt $D/env-pos27-102.sh $D/results/nb/nbtest-up27.failed $D/results/nb/nbtest-up27-102.failed $D/results/nb/nbtest-pos27-102.failed 2>&1
ls $D/p24wt/bench/results/2026-12-02-arch/p102_make.sh
ls $D/pf27/specs | head -20
ls $D/pos27wt/bench/specs | tail -5; ls $D/pf27wt/bench/specs | grep -E "191[0-9]"
ls $D/results | grep -E "^(rc-|rchost|rcnr)" | head
