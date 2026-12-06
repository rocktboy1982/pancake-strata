#!/bin/sh
# reproduces the failing build-system regeneration of build-p24 (queue paused, box idle) and keeps the output
D=/home/dan/clone-of-d/pancake-box/leads-test
OUT=$D/results/diag-regen.txt
{ echo "== $(date +%T) regenerate build-p24";
  cd $D/build-p24 && /home/linuxbrew/.linuxbrew/bin/cmake --regenerate-during-build -S$D/p24wt/engine -B$D/build-p24 2>&1 | tail -40;
  echo "rc=$?"; } > $OUT 2>&1
head -60 $OUT | cut -c1-260
