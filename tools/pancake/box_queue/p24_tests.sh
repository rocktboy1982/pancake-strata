#!/bin/sh
# p24tests.sh: the full ctest of build-p24 (--timeout 120 -j1), counts and every failing test name.
# Baseline to compare with (box, positives b22caf3a4, T-1973): 402 of 404 pass; failures native_grouped_parity (T-1185) and ple_parity (env) only.
D=/home/dan/clone-of-d/pancake-box/leads-test
. $D/env-p24.sh || exit 1
O=$D/results/p24tests; mkdir -p $O
/home/linuxbrew/.linuxbrew/bin/ctest --test-dir $D/build-p24 --timeout 120 -j1 --output-on-failure > $O/ctest-p24.log 2>&1
rc=$?
echo "ctest rc=$rc"
if grep -q "No tests were found" $O/ctest-p24.log || ! grep -qE "tests passed|tests failed" $O/ctest-p24.log; then echo "ERROR: ctest ran no tests"; exit 1; fi
grep -E "tests passed|tests failed" $O/ctest-p24.log
grep -E "\*\*\*(Failed|Timeout|Exception)|Not Run|\(Failed\)|\(Timeout\)" $O/ctest-p24.log | sed -E 's/^ *[0-9]+\/[0-9]+ Test +#[0-9]+: //' | cut -c1-90 > $O/failing.txt
wc -l < $O/failing.txt; head -60 $O/failing.txt
# the tests of this port's switches (name fragments), and upstream's new peer / deterministic tests
for n in sampler_greedy gdn_gate verify_ecap defer_ kmiss prompt_tail swap_budget message_cut cache_diverge grammar conversation_cache_publication gr_parity_down_pf rdna_mmvq rdna_gr dpp_shfl dequant_wide hip_prefill_fused arch_defaults lookup_default iq_embed kv_stream ple_reader qsa_ native_moe peer deterministic; do echo "$n: $(grep -E "Test +#[0-9]+: [a-z0-9_]*$n" $O/ctest-p24.log | grep -c Passed) passed, $(grep -E "Test +#[0-9]+: [a-z0-9_]*$n" $O/ctest-p24.log | grep -vc Passed) not passed"; done
echo P24CTEST_DONE
exit 0
