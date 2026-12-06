#!/bin/sh
# READ-ONLY greps of the engine source tree -> $D/hl/ftcp/src_*.txt
D=/home/dan/clone-of-d/pancake-box/leads-test
W=$D/dev27wt
O=$D/hl/ftcp
ls "$W" > "$O/src_top.txt"
git -C "$W" ls-files | sed 's#/[^/]*$##' | sort | uniq -c | sort -rn | head -40 >> "$O/src_top.txt"
git -C "$W" grep -n 'MAP_HUGETLB' -- . ':!*.md' 2>/dev/null | head -20 > "$O/src_hugetlb.txt"
git -C "$W" grep -n -e 'env.def' -e 'STRATA_ENV_DEF' -e 'lazily' -- . ':!*.md' 2>/dev/null | head -40 > "$O/src_envdef.txt"
git -C "$W" grep -n -i -e 'request.*override' -e 'per-request' -e 'overrides' -- 'csrc' 'src' 'strata' 2>/dev/null | head -60 > "$O/src_reqovr.txt"
git -C "$W" grep -c 'getenv' -- . 2>/dev/null | sort -t: -k2 -nr | head -40 > "$O/src_getenv_counts.txt"
git -C "$W" grep -n 'STRATA_REQUEST_ECAP' -- . 2>/dev/null | head -20 > "$O/src_ecap.txt"
