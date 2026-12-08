#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
grep -E 'START|END|FAIL' run.log | tail -9 | cut -c1-130
echo "## q2hprof out"; tail -n 6 out/q2hprof.log | cut -c1-200
f=$(ls -t results/q2h/q2hprof-*.stdout | head -1); echo "## $f"; sed -n '/^summary/,$p' $f | cut -c1-200 | head -34
echo "## pwr2"; sed -n 1,12p results/s1pwr.stdout 2>/dev/null | cut -c1-200
tail -n 8 out/nbs1-pwr2.log | cut -c1-200
