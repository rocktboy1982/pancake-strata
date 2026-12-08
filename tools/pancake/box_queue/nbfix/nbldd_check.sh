#!/bin/sh
# read-only: how do the new builds resolve ROCm libraries with the build recipe's LD_LIBRARY_PATH?
D=/home/dan/clone-of-d/pancake-box/leads-test
sed -n 1,6p $D/build4.sh | cut -c1-160
ls -d /opt/rocm/core-10.0 /opt/rocm/core-10.0/lib 2>&1 | head -3
for b in build-pos27 build-up27; do
  echo "== $b"
  LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib ldd $D/$b/strata | grep -E 'hip|hsa' | cut -c1-150
done
tail -n 3 $D/results/q20ret.log | cut -c1-150
