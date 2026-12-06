#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
echo "== mem_policy.sh"; cat hl/ft/mem_policy.sh | cut -c1-200 | head -60
echo "== ffgap.sh"; cat hl/ffgap.sh | cut -c1-200 | head -50
echo "== sysctl now"; cat /proc/sys/vm/min_free_kbytes /proc/sys/vm/watermark_scale_factor /proc/sys/vm/watermark_boost_factor
grep -E 'START|END|FAIL' run.log | tail -2 | cut -c1-90
