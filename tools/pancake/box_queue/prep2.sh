#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
sed -i 's/\r$//' devbuild.sh; sh -n devbuild.sh && echo script-ok
cd $D/wt && git fetch -q -f ../dev.bundle origin/dev:refs/heads/devhead && git -C $D/devwt checkout -q -f --detach devhead && git -C $D/devwt log --oneline -1 | tee $D/results/devbuild-head.txt
cd $D
rm -rf build-dev && echo "build-dev removed"
ls $D/devwt/build-hip -ld | cut -c1-110
ls state | grep -E 'devbuild|devctest|sc1|failed' | head
ls | grep PAUSE
grep -n 'qsa_merge_daily_parity' devwt/engine/cmake/strata_gpu_engine.cmake | head -4 | cut -c1-130
