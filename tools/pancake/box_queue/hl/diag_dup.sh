#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/p24wt
echo "== occurrences"; grep -n 'ink_hip_port1_test' engine/CMakeLists.txt | cut -c1-200
echo "== status"; git status --short | head -8
echo "== log"; git log --oneline -6 | cut -c1-110
echo "== files with the target"; git grep -n 'ink_hip_port1_test' -- engine | cut -c1-160 | head -10
echo "== lines 370-395"; sed -n 372,395p engine/CMakeLists.txt | cut -c1-160
