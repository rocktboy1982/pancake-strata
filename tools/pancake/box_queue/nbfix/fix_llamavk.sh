#!/bin/sh
# the 12:05-12:08 cascade: rd_patch refused 'llama-vk too large to copy' (a script references $D/llama-vk): rd_patch.py now skips llama-vk (SKIP_TOP). Rename the .failed markers of exactly those stages so they rerun (kept, not deleted).
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
for m in $(find state -maxdepth 1 -name '*.failed' -newermt '2026-12-05 12:05:30' | sort); do
  n=$(basename $m .failed)
  if grep -q 'llama-vk too large' out/$n.log 2>/dev/null; then mv $m $m.llamavk-1213 && echo "renamed $n"; else echo "KEPT (other cause) $n"; fi
done
grep -E 'START|END|FAIL|INTERRUPT' run.log | tail -2 | cut -c1-100
ls LEADS_PAUSE
