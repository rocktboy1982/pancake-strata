#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
T=$D/dev27wt
grep -rn "TAIL_RENORM\|route tail renorm\|tail renorm" $T --include=*.cpp --include=*.hpp --include=*.cu --include=*.h --include=*.cuh -l 2>/dev/null | head
echo ----
grep -rn "TAIL_RENORM\|route tail renorm\|is NOT taken\|has no effect" $T --include=*.cpp --include=*.hpp --include=*.cu --include=*.h 2>/dev/null | cut -c1-260 | head -30
echo ---- run.log tail
tail -3 $D/run.log
ls $D/state | grep -E "(running|^nbtrnq|^nbtrnt|^nbtlg)" 
grep -c . $D/stages.txt
ls -la $D/hl/stages.lock 2>&1 | head -2
