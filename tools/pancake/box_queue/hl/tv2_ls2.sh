#!/bin/sh
# READ-ONLY listing helper: names/sizes only
D=/home/dan/clone-of-d/pancake-box/leads-test
cd "$D/results" || exit 1
for d in s1q36fl s1q36res ft-q36-d1 ft-q36-d1b pf27tim pf27fa pf27orn q2hpwr q2hlook q2hprof gp-q20-qg3 ft-stack-iq2xs; do
  echo "## $d"
  ls -l --time-style=+%m-%d_%H:%M "$d" 2>/dev/null | awk '{print $5, $6, $7}' | head -14
done
echo "## top-level files with q2h/pwr/pf27"
ls | grep -E "q2h|pwr|pf27|gp-q20" | head -30
