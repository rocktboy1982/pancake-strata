#!/bin/sh
# READ-ONLY: runs the quick probes in sequence (about 20 s). threads / cstate / sample need a RUNNING engine and are NOT included: queue them inside a decode stage window.
D=${D:-/home/dan/clone-of-d/pancake-box/leads-test}; H=$D/hl
for p in mem cpu pcie gpu gpulog vm storage sw; do sh $H/hw_$p.sh > /dev/null 2>&1; echo "probe $p rc=$?"; done
echo "HW_ALL_DONE results in $D/results/hw-*.txt"
