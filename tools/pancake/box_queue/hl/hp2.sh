#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
date +%T; grep -E 'HugePages_(Total|Free)|MemAvailable' /proc/meminfo
ps -eo pid,etime,rss,args | grep -E 'build-dev27-102/[s]trata' | head -3 | cut -c1-140
grep -rn -E 'MAP_HUGETLB' dev27wt/engine/src dev27wt/engine/include 2>/dev/null | head -6 | cut -c1-200
grep -rn -E 'HUGETLB|HUGEPAGE|hugepage' dev27wt/engine/include/strata/core/env.def dev27wt/engine/src/core/*.def 2>/dev/null | head -6 | cut -c1-200
tail -n 6 results/trnqg.stdout | cut -c1-200
