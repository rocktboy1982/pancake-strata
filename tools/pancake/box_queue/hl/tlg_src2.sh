#!/bin/sh
T=/home/dan/clone-of-d/pancake-box/leads-test/dev27wt
sed -n 2120,2150p $T/engine/src/core/verify.cpp | cut -c1-240
echo -----
grep -n "tail_renorm_env\|tail_renorm_launch\|renorm_rows\|route tail renorm" $T/engine/src/core/verify.cpp | cut -c1-220 | head -20
echo ----
grep -n "route tail skip" $T/engine/src/program/generate.cpp | cut -c1-200 | head
grep -rn "force-check\|force_check\|forced" $T/engine/src/program/*.cpp 2>/dev/null | cut -c1-160 | head -8
