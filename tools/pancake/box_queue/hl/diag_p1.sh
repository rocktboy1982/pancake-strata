#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
echo "== newest files in build-p24"; ls -t $D/build-p24 | head -5
for f in $D/build-p24/CMakeFiles/CMakeError.log $D/build-p24/CMakeFiles/CMakeConfigureLog.yaml; do [ -f $f ] && { echo "== $f ($(stat -c %y $f))"; tail -15 $f | cut -c1-220; }; done
echo "== ink_port1 make script log lines"; grep -n -i 'regenerat\|cd \|build.log\|tee' $D/inkling/ink_port1_make.sh | head -12 | cut -c1-200
echo "== p24wt head"; git -C $D/p24wt log --oneline -2 2>&1 | cut -c1-100
echo "== engine CMake lists present"; ls $D/p24wt/engine | head -5; ls $D/p24wt/engine/CMakeLists.txt
