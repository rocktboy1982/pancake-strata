#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
tar xmf $D/plesync.tar -C $D/d24wt || exit 1
sed -i "s/$//" $D/d24wt/bench/results/2026-12-02-arch/ple_postready_warm.sh $D/d24wt/bench/results/2026-12-02-arch/ple_fincore.sh
exit 0
