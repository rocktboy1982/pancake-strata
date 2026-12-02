#!/bin/sh
# mrg102_tests.sh (stage m102tests): the GPU prefill / GEMM / WMMA / decode-kernel ctest subset of build-102 (ROCm 10.2), --timeout 120 -j1 like mrg_tests3.sh.  Box job, NOT RUN.
# Why a subset: a new compiler (LLVM 24 for 23) and a new runtime can change a kernel's registers, spills and numerics; these tests are the device-kernel parity tests.
# Baseline: the same names on build-mrg (ROCm 10.0) passed in results/mrgtests (513 tests, 11 failed, none of them in this list except the three CONTROLS below, which
#   failed there already: native_grouped_parity, qsa_merge_daily_parity_default, qsa_merge_daily_parity_daily).  MEASURED duration of this list on build-mrg: about 105 s
#   (sum of the per-test times in that log; hip_pf_cover_test 36 s, qsa_scores_gfx1100_parity 14 s, the two qsa_shared_scan 18 s, qsa_nr 7 s).  The ctest per-test TIMEOUT properties
#   (300 / 600 s on some tests) win over --timeout 120, as in mrgtests3.
# Reading it: a test that passed on 10.0 and fails on 10.2 = a miscompile / precision change / resource problem of that kernel family: stop, send the log.  A SKIP (rc 77, 'Skipped')
#   on a gfx1100 box is not expected for the parity tests (the 10.0 run skipped only hip_prefill_hcd_exact_parity, hip_prefill_fused_q36, _q8gu, _q6k, and hip_prefill_hipblaslt_gemm
#   because STRATA_HIPBLASLT_TUNING was unset: this script runs that one WITH a table, see stage 2).  A kernel that now spills or uses too many VGPRs shows as a TIMEOUT or a slow
#   test here (compare the per-test seconds in ctest-102.log with the list in the header: 10.0 times) and in the resource dump of stage m102res.
# Optional heavy list (stage m102tests-iq, MODE=iq): the six hip_prefill_fused_iq* expert kernels, 31-90 s each on 10.0 (measured, about 5.5 min together).
D=/home/dan/clone-of-d/pancake-box/leads-test
. $D/env-mrg102.sh || exit 1
MODE=${MODE:-core}
O=$D/results/m102tests; mkdir -p $O
CT=/home/linuxbrew/.linuxbrew/bin/ctest
if [ "$MODE" = iq ]; then
  LIST="hip_prefill_fused_iq|hip_prefill_fused_iq_f16|hip_prefill_fused_iq_colskip|hip_prefill_fused_iq_q8d|hip_prefill_fused_iq_tq|hip_prefill_fused_iq_tqh"
  LOG=$O/ctest-102-iq.log
else
  LIST="hipblaslt_tuning_test|hipblaslt_policy_test|tuning_header_arch_family_test|hip_prefill_wmma_gemm_parity|hip_prefill_gemm|hip_gemm_f16_io_parity|gemm_dequant_side_parity|hip_pf_cover_test|hip_prefill_native_batch|hip_prefill_gr_write_norm_parity|hip_prefill_fused_moe|hip_prompt_attn_wmma|hip_decode_attn_wmma_parity|hip_qsa_nr_parity|qsa_scores_gfx1100_parity|qsa_shared_scan_parity|qsa_shared_scan_parity_on|qsa_parity|qsa_topk_parity|qsa_topk_parity_reg_always|rdna_wave_parity|rdna_wave_parity_tsum|rdna_wave_parity_rdna|rdna_mmvq_parity|rdna_mmvq_parity_native|rdna_mmvq_parity_maxcols16|rdna_gr_parity|rdna_gr_parity_q8|rdna_gr_parity_q8_fused|rdna_gr_q8_parity|rdna_gr_q8_parity_a8|rdna_gr_q8_parity_a8_injup|rdna_gr_q8_parity_a8_fused|gdn_wmma_ck_test|native_grouped_parity|qsa_merge_daily_parity_default|qsa_merge_daily_parity_daily"
  LOG=$O/ctest-102.log
fi
echo "m102tests MODE=$MODE ROCM_PATH=$ROCM_PATH build=$D/build-102 $(date +%T)"
$CT --test-dir $D/build-102 -R "^($LIST)\$" --timeout 120 -j1 --output-on-failure > $LOG 2>&1
rc=$?
echo "ctest rc=$rc"
if grep -q "No tests were found" $LOG || ! grep -qE "tests passed|tests failed" $LOG; then echo "ERROR: ctest ran no tests (see $LOG)"; exit 1; fi
grep -E "tests passed|tests failed" $LOG
grep -E "\*\*\*(Failed|Timeout|Exception|Skipped)|Not Run|\(Failed\)|\(Timeout\)" $LOG | sed -E 's/^ *[0-9]+\/[0-9]+ Test +#[0-9]+: //' | cut -c1-90 > $O/failing-$MODE.txt
echo "failing / skipped: $(wc -l < $O/failing-$MODE.txt)"; cat $O/failing-$MODE.txt
grep -E "Test +#[0-9]+:" $LOG | sed -E 's/^ *[0-9]+\/[0-9]+ Test +#[0-9]+: //' | cut -c1-90 > $O/times-$MODE.txt
if [ "$MODE" = core ]; then
  # stage 2: the hipBLASLt smoke test only runs with a table of THIS version (ctest above: it is not in the list, it would skip without the env)
  for T in $D/tune102/gfx1100-hipblaslt-100500.txt $D/mrgwt/terminal/tools/hip/gfx1100-hipblaslt-100500.txt; do
    [ -f "$T" ] || { echo "hip_prefill_hipblaslt_gemm: no table $T (skipped this run)"; continue; }
    STRATA_HIPBLASLT_TUNING=$T $CT --test-dir $D/build-102 -R "^hip_prefill_hipblaslt_gemm\$" --timeout 120 -j1 --output-on-failure > $O/ctest-102-hlt-$(basename $(dirname $T)).log 2>&1
    echo "hip_prefill_hipblaslt_gemm with $T: rc=$? ($(grep -E 'Passed|Failed|Skipped|Timeout' $O/ctest-102-hlt-$(basename $(dirname $T)).log | head -1 | sed -E 's/^ *[0-9]+\/[0-9]+ Test +#[0-9]+: //'))"
  done
fi
echo M102TESTS_DONE
exit 0
