#!/bin/sh
# d24tests.sh: the full ctest of build-d24 (--timeout 120 -j1), counts and every failing test name.
# Baselines to compare with: box positives b22caf3a4 (T-1973): 402 of 404 pass, failures native_grouped_parity (T-1185) and ple_parity (env) only; then the p24tests result (port/v0224, same ctest) - a test failing here and not there is a dev-delta regression.
D=/home/dan/clone-of-d/pancake-box/leads-test
. $D/env-d24.sh || exit 1
O=$D/results/d24tests; mkdir -p $O
/home/linuxbrew/.linuxbrew/bin/ctest --test-dir $D/build-d24 --timeout 120 -j1 --output-on-failure > $O/ctest-d24.log 2>&1
rc=$?
echo "ctest rc=$rc"
if grep -q "No tests were found" $O/ctest-d24.log || ! grep -qE "tests passed|tests failed" $O/ctest-d24.log; then echo "ERROR: ctest ran no tests"; exit 1; fi
grep -E "tests passed|tests failed" $O/ctest-d24.log
grep -E "\*\*\*(Failed|Timeout|Exception)|Not Run|\(Failed\)|\(Timeout\)" $O/ctest-d24.log | sed -E 's/^ *[0-9]+\/[0-9]+ Test +#[0-9]+: //' | cut -c1-90 > $O/failing.txt
wc -l < $O/failing.txt; head -60 $O/failing.txt
# the tests of this port's switches (name fragments), and upstream's new peer / deterministic tests
for n in dual_drafter ctx_gate bfla qsa_ q36_requant snapshot_pin spec_adapt bandit kmiss_tier pool_preread miss_skip kq_maxcols window_split pa_vfrag gr_rdna sampler_greedy gdn_gate verify_ecap defer_ kmiss prompt_tail swap_budget message_cut cache_diverge grammar conversation_cache_publication gr_parity_down_pf rdna_mmvq rdna_gr dpp_shfl dequant_wide hip_prefill_fused arch_defaults lookup_default iq_embed kv_stream ple_reader qsa_ native_moe peer deterministic; do echo "$n: $(grep -E "Test +#[0-9]+: [a-z0-9_]*$n" $O/ctest-d24.log | grep -c Passed) passed, $(grep -E "Test +#[0-9]+: [a-z0-9_]*$n" $O/ctest-d24.log | grep -vc Passed) not passed"; done
echo D24CTEST_DONE
exit 0
