#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
sh hl/ft/mem_policy.sh status 2>&1 | head -n 20 | cut -c1-200
echo "--- plan P1"; sh hl/ft/mem_policy.sh plan P1 2>&1 | head -n 12 | cut -c1-200
echo "--- apply P1"; sh hl/ft/mem_policy.sh apply P1 --yes 2>&1 | head -n 12 | cut -c1-200
echo "--- after"; for k in min_free_kbytes watermark_scale_factor watermark_boost_factor; do echo "$k=$(cat /proc/sys/vm/$k)"; done
date +%T; grep -E 'START|END|FAIL' run.log | tail -2 | cut -c1-90
