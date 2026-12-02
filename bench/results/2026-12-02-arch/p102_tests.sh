#!/bin/sh
# p102_tests.sh (stage p102tests): the GPU prefill / GEMM / WMMA / decode-kernel ctest subset of build-p24-102 (ROCm 10.2), --timeout 120 -j1, the same 37 names as mrg102_tests.sh, plus
#   * a CONTROL in the same session: hip_prefill_gr_write_norm_parity and native_grouped_parity on build-p24 (ROCm 10.0), run under env-p24.sh (T-2001 on the v0.2.23 dev build: the first passes on 10.0, the second is a known failure on both)
#   * DIRECT runs of the parity binary on both builds (the per-case lines 'T=.. ldx=.. identical|DIFFERS' and the MISMATCH lines are only in the log, ctest prints them on failure only)
#   * the hipBLASLt smoke test hip_prefill_hipblaslt_gemm with a table of THIS version (10.2: the tuned table $D/tune102p/ if it exists and the shipped terminal/tools/hip/gfx1100-hipblaslt-100500.txt; 10.0: the 100401 table)
# Box job, NOT RUN (PC session 2026-12-02, branch dev-r102).  Adapted from mrg102_tests.sh.
# MODE=core (default): the 37-name list.  MODE=iq: the six hip_prefill_fused_iq* expert kernels (31-90 s each on 10.0, about 5.5 min together).  MODE=gate: no test runs: ctest -N of both builds and the names of the list that
#   the port does NOT have (stage p102res; replaces kres.sh, whose per-kernel dump found 0 kernels).
# The 37 names come from the v0.2.23-era dev tree: a name the port does not build is reported ('absent in the port': informational) and simply not run; the run fails only on a test that RAN and failed.
# Baseline reading (v0.2.23 dev, box 2026-12-02, T-2000): 35 of 37 pass on 10.2; native_grouped_parity fails on both toolchains (known); hip_prefill_gr_write_norm_parity failed ONLY on 10.2, only the case T=257 ldx=10241
#   (rs 22 of 1028 words, xn16_lo 1147 of 2631936 words).  Expected on the port: the same two failures, unless the port changed these kernels (the port's kernels.cu has the same scalar fallback).  A test that passed on 10.0 and fails on 10.2 = a
#   miscompile / precision change / resource problem of that kernel family: stop, send the log.  A SKIP (rc 77) on a gfx1100 box is not expected for the parity tests.
D=/home/dan/clone-of-d/pancake-box/leads-test
. $D/env-p24-102.sh || exit 1
MODE=${MODE:-core}
O=$D/results/p102tests; mkdir -p $O
CT=/home/linuxbrew/.linuxbrew/bin/ctest
B2=$D/build-p24-102; B0=$D/build-p24
CORE="hipblaslt_tuning_test|hipblaslt_policy_test|tuning_header_arch_family_test|hip_prefill_wmma_gemm_parity|hip_prefill_gemm|hip_gemm_f16_io_parity|gemm_dequant_side_parity|hip_pf_cover_test|hip_prefill_native_batch|hip_prefill_gr_write_norm_parity|hip_prefill_fused_moe|hip_prompt_attn_wmma|hip_decode_attn_wmma_parity|hip_qsa_nr_parity|qsa_scores_gfx1100_parity|qsa_shared_scan_parity|qsa_shared_scan_parity_on|qsa_parity|qsa_topk_parity|qsa_topk_parity_reg_always|rdna_wave_parity|rdna_wave_parity_tsum|rdna_wave_parity_rdna|rdna_mmvq_parity|rdna_mmvq_parity_native|rdna_mmvq_parity_maxcols16|rdna_gr_parity|rdna_gr_parity_q8|rdna_gr_parity_q8_fused|rdna_gr_q8_parity|rdna_gr_q8_parity_a8|rdna_gr_q8_parity_a8_injup|rdna_gr_q8_parity_a8_fused|gdn_wmma_ck_test|native_grouped_parity|qsa_merge_daily_parity_default|qsa_merge_daily_parity_daily"
IQ="hip_prefill_fused_iq|hip_prefill_fused_iq_f16|hip_prefill_fused_iq_colskip|hip_prefill_fused_iq_q8d|hip_prefill_fused_iq_tq|hip_prefill_fused_iq_tqh"
absent() { # absent BUILD LIST: the names of LIST that ctest -N of BUILD does not know (informational)
  $CT --test-dir $1 -N 2>/dev/null | sed -n -E 's/^ *Test +#[0-9]+: +//p' | sort -u > $O/known-$(basename $1).txt
  for n in $(echo "$2" | tr '|' ' '); do grep -qx "$n" $O/known-$(basename $1).txt || echo "$n"; done
}
if [ "$MODE" = gate ]; then
  echo "p102tests MODE=gate $(date +%T)"
  for b in $B0 $B2; do echo "$(basename $b): $($CT --test-dir $b -N 2>&1 | tail -1)  (strata: $(ls -l --time-style=+%F_%T $b/strata 2>/dev/null | awk '{print $6}'))"; done
  echo "absent in the port (build-p24-102), core list:"; absent $B2 "$CORE" | tee $O/absent-core.txt | tr '\n' ' '; echo
  echo "absent in the port (build-p24-102), iq list:"; absent $B2 "$IQ" | tr '\n' ' '; echo
  echo "tests of build-p24 not in build-p24-102 (must be none): $(comm -23 $O/known-build-p24.txt $O/known-build-p24-102.txt | wc -l)"
  echo M102GATE_DONE; exit 0
fi
if [ "$MODE" = iq ]; then LIST=$IQ; LOG=$O/ctest-102-iq.log; else LIST=$CORE; LOG=$O/ctest-102.log; fi
echo "p102tests MODE=$MODE ROCM_PATH=$ROCM_PATH build=$B2 $(date +%T)"
echo "absent in the port (not run): $(absent $B2 "$LIST" | tr '\n' ' ')"
$CT --test-dir $B2 -R "^($LIST)\$" --timeout 120 -j1 --output-on-failure > $LOG 2>&1
rc=$?
echo "ctest rc=$rc"
if grep -q "No tests were found" $LOG || ! grep -qE "tests passed|tests failed" $LOG; then echo "ERROR: ctest ran no tests (see $LOG)"; exit 1; fi
grep -E "tests passed|tests failed" $LOG
grep -E "\*\*\*(Failed|Timeout|Exception|Skipped)|Not Run|\(Failed\)|\(Timeout\)" $LOG | sed -E 's/^ *[0-9]+\/[0-9]+ Test +#[0-9]+: //' | cut -c1-90 > $O/failing-$MODE.txt
echo "failing / skipped: $(wc -l < $O/failing-$MODE.txt)"; cat $O/failing-$MODE.txt
grep -E "Test +#[0-9]+:" $LOG | sed -E 's/^ *[0-9]+\/[0-9]+ Test +#[0-9]+: //' | cut -c1-90 > $O/times-$MODE.txt
if [ "$MODE" = core ]; then
  # CONTROL (10.0, same session, same commit): the two tests that matter for the comparison
  ( . $D/env-p24.sh && echo "control env: ROCM_PATH=$ROCM_PATH build=$B0" && \
    $CT --test-dir $B0 -R "^(hip_prefill_gr_write_norm_parity|native_grouped_parity)\$" --timeout 120 -j1 --output-on-failure > $O/ctest-100-control.log 2>&1; \
    echo "control (10.0) ctest rc=$?: $(grep -E 'tests passed|tests failed' $O/ctest-100-control.log)"; \
    grep -E "\*\*\*(Failed|Timeout|Exception|Skipped)" $O/ctest-100-control.log | sed -E 's/^ *[0-9]+\/[0-9]+ Test +#[0-9]+: //' | cut -c1-90 )
  # DIRECT runs of the parity binary: the per-case lines (which ldx / T differs)
  for b in $B0 $B2; do
    exe=$(find $b -maxdepth 3 -name hip_prefill_gr_write_norm_parity -type f 2>/dev/null | head -1)
    [ -x "$exe" ] || { echo "direct: no hip_prefill_gr_write_norm_parity binary under $b"; continue; }
    if [ "$b" = "$B0" ]; then RT=/opt/rocm/core-10.0; else RT=/opt/rocm/core-10.2; fi
    ( export LD_LIBRARY_PATH=$RT/lib ROCM_PATH=$RT; "$exe" > $O/direct-$(basename $b).txt 2>&1; echo "direct $(basename $b) (ROCm $RT) rc=$?: $(grep -c identical $O/direct-$(basename $b).txt) identical, $(grep -c DIFFERS $O/direct-$(basename $b).txt) DIFFERS; $(tail -1 $O/direct-$(basename $b).txt)" )
    grep -E "MISMATCH|DIFFERS" $O/direct-$(basename $b).txt | head -12
  done
  # the hipBLASLt smoke test only runs with a table of THIS version (it is not in the list above: it would skip without the env)
  for T in $D/tune102p/gfx1100-hipblaslt-100500.txt $D/p24wt/terminal/tools/hip/gfx1100-hipblaslt-100500.txt; do
    [ -f "$T" ] || { echo "hip_prefill_hipblaslt_gemm (10.2): no table $T (skipped this run)"; continue; }
    L2=$O/ctest-102-hlt-$(basename $(dirname $T)).log
    STRATA_HIPBLASLT_TUNING=$T $CT --test-dir $B2 -R "^hip_prefill_hipblaslt_gemm\$" --timeout 120 -j1 --output-on-failure > $L2 2>&1
    echo "hip_prefill_hipblaslt_gemm 10.2 with $T: rc=$? ($(grep -E 'Passed|Failed|Skipped|Timeout' $L2 | head -1 | sed -E 's/^ *[0-9]+\/[0-9]+ Test +#[0-9]+: //'))"
  done
  T0=$D/p24wt/terminal/tools/hip/gfx1100-hipblaslt-100401.txt
  if [ -f "$T0" ]; then
    ( . $D/env-p24.sh; STRATA_HIPBLASLT_TUNING=$T0 $CT --test-dir $B0 -R "^hip_prefill_hipblaslt_gemm\$" --timeout 120 -j1 --output-on-failure > $O/ctest-100-hlt.log 2>&1
      echo "hip_prefill_hipblaslt_gemm 10.0 (control) with $T0: rc=$? ($(grep -E 'Passed|Failed|Skipped|Timeout' $O/ctest-100-hlt.log | head -1 | sed -E 's/^ *[0-9]+\/[0-9]+ Test +#[0-9]+: //'))" )
  fi
fi
echo M102TESTS_DONE
exit 0
