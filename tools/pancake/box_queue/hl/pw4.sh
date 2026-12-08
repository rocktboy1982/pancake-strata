#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/results/q2h/q2hpwr-20261206-015511
for a in pwr-r0-a0 ecap-pwr-r0-a0 ref-r0-a0; do echo "## $a"; grep -i -c -E 'power' $a.engine.log; grep -i -E 'power profile|GPU_POWER|dpm|compute' $a.engine.log | head -3 | cut -c1-200; done
grep -n -i 'GPU_POWER' pwr.json ecap-pwr.json 2>/dev/null | head -4 | cut -c1-200
grep -rn -i 'gpu_power' $D/q2h27/q2h_run.sh | head -8 | cut -c1-200
grep -rn -i 'gpu_power' $D/q2h27wt/tools/pancake/abtest.py 2>/dev/null | head -3 | cut -c1-200
