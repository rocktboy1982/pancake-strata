#!/bin/sh
# mrgtests2.sh: the full ctest of build-mrg (--timeout 120 -j1), counts and every failing test name
D=/home/dan/clone-of-d/pancake-box/leads-test
. $D/env-mrg.sh || exit 1
O=$D/results/mrgtests2; mkdir -p $O
/home/linuxbrew/.linuxbrew/bin/ctest --test-dir $D/build-mrg -R "conversation_snapshot_test|qsa_merge_daily_parity|expert_cache_segmented_vmmrange" --timeout 120 -j1 --output-on-failure > $O/ctest-dev.log 2>&1
rc=$?
echo "ctest rc=$rc"
if grep -q "No tests were found" $O/ctest-dev.log || ! grep -qE "tests passed|tests failed" $O/ctest-dev.log; then echo "ERROR: ctest ran no tests"; exit 1; fi
grep -E "tests passed|tests failed" $O/ctest-dev.log
grep -E "\*\*\*(Failed|Timeout|Exception)|Not Run|\(Failed\)|\(Timeout\)" $O/ctest-dev.log | sed -E 's/^ *[0-9]+\/[0-9]+ Test +#[0-9]+: //' | cut -c1-90 > $O/failing.txt
wc -l < $O/failing.txt; head -60 $O/failing.txt
for n in prompt_tail swap_budget message_cut cache_diverge defer_ iq_avx2 prefill_restore arch_defaults pool_static accept_ctl spec_adapt qsa_ native_moe; do echo "$n: $(grep -E "Test +#[0-9]+: $n|Test +#[0-9]+: [a-z0-9_]*$n" $O/ctest-dev.log | grep -c Passed) passed, $(grep -E "Test +#[0-9]+: [a-z0-9_]*$n" $O/ctest-dev.log | grep -vc Passed) not passed"; done
echo DEVCTEST_DONE
exit 0
