#!/bin/sh
# ktparity.sh: the qsa_select parity tests of the kernel-tuning branch, three runs (no variable, STRATA_KTUNE_TOPK=1, STRATA_KTUNE_SCORES=1): bitwise ids and scores must equal
D=/home/dan/clone-of-d/pancake-box/leads-test
. $D/env-kt.sh || exit 1
CT=/home/linuxbrew/.linuxbrew/bin/ctest
O=$D/results/ktparity; mkdir -p $O
R='qsa_select|qsa_topk|qsa_scores|qsa_slots|qsa_pattn|qsa_merge'
$CT --test-dir $D/build-kt -N -R "$R" > $O/test-list.txt 2>&1
for v in none STRATA_KTUNE_TOPK STRATA_KTUNE_SCORES; do
  if [ $v = none ]; then env $CT --test-dir $D/build-kt -R "$R" --output-on-failure --timeout 600 > $O/run-$v.txt 2>&1
  else env $v=1 $CT --test-dir $D/build-kt -R "$R" --output-on-failure --timeout 600 > $O/run-$v.txt 2>&1; fi
  echo "== $v: $(grep -E 'tests passed|tests failed' $O/run-$v.txt | tail -1)"
  grep -E 'Test +#|Failed|Timeout' $O/run-$v.txt | cut -c1-100
done
echo KTPARITY_DONE
