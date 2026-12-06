#!/bin/sh
# s1_probe_flags.sh : READ-ONLY. Which env / option names does each build's executable carry? (grep -a on the binary; nothing is executed)
D=${S1_D:-/home/dan/clone-of-d/pancake-box/leads-test}
NAMES="STRATA_Q36_FA STRATA_Q36_FA_HEAVY_FIRST STRATA_Q36_ATT_GROUPED STRATA_DENSE_MMQ STRATA_Q36_PROMPT_SWAPS --expert-slots --expert-vram STRATA_QSA_SPLIT_GRID STRATA_DECODE_ORDER_SMALL STRATA_DECODE_COPY_BATCH STRATA_VERIFY_SHARED_SCAN STRATA_SWAP_BUDGET_CLOCK STRATA_COMBINE_CPU STRATA_VERIFY_ECAP_MIN_ROWS STRATA_INK_MAX_PREFILL_CHUNK STRATA_CACHE_STATS conversation-cache-swap-block-mib --suffix-draft --lookup-max-t one-hipMemcpyBatchAsync hybrid-experts"
for b in ${S1_BUILDS:-build-p24 build-d24 build-dm build-dev build-mrg build-q20 build-ink}; do
  e=$D/$b/strata
  [ -f "$e" ] || { echo "$b: no executable"; continue; }
  echo "== $b $(ls -l --time-style=+%F_%T "$e" | awk '{print $6" "$5}')"
  for n in $NAMES; do
    pat=$n
    [ "$n" = "one-hipMemcpyBatchAsync" ] && pat="go as one hipMemcpyBatchAsync"
    [ "$n" = "hybrid-experts" ] && pat="hybrid experts: %d of"
    c=$(grep -a -c -F -e "$pat" "$e" 2>/dev/null)
    echo "  $n=$c"
  done
done
