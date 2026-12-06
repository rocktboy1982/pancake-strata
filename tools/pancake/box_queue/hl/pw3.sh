#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
f=$(ls -t results/q2h/q2hpwr-*.stdout | head -1)
grep -n -i -E 'power|COMPUTE|profile|dpm' $f | head -12 | cut -c1-220
echo "## jsonl keys"; head -c 600 results/q2h/q2hpwr-20261206-015511.jsonl; echo
grep -c . results/q2h/q2hpwr-20261206-015511.jsonl
echo "## other logs"; ls results/q2h/q2hpwr-20261206-015511 | head -12
grep -h -i -E 'power profile|GPU_POWER' results/q2h/q2hpwr-20261206-015511/*.log 2>/dev/null | head -6 | cut -c1-200
