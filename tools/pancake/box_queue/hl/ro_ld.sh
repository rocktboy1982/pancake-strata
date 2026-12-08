#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
for w in p24wt d24wt; do
  echo "== $w"
  for f in $D/$w/tools/pancake/ab*.py; do grep -n 'LD_LIBRARY_PATH\|STRATA_ROCM_ROOT\|ROCM_PATH' "$f" | cut -c1-210 | head -14; done
done
ls $D/*.patch 2>/dev/null | head
