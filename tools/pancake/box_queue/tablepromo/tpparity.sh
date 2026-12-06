#!/bin/sh
# tpparity.sh (stage tpparity): the repo tests that cover the hipBLASLt table, on build-tp-102 (10.2 libs).  NOT RUN.  ESTIMATE (not measured): 1-3 min.
#   tuning_header_arch_family_test   header / arch-family / V1+V2 version rule (host)         hipblaslt_tuning_test   table parser, gfx1103 cwsr guard (host)
#   hip_prefill_hipblaslt_gemm       GPU: Gemm with the table vs hipBLASEx on bf16 N48 K2560 ldy96 T4096 and f16 N512 K2560 ldy512 T4096 (rows exist in the 73-row table); SKIPs without STRATA_HIPBLASLT_TUNING
D=${D:-/home/dan/clone-of-d/pancake-box/leads-test}
R=$D/results; O=$R/tpparity.txt; B=$D/build-tp-102
fail() { echo "ERROR tpparity: $2" | tee -a $O; echo "$1" > $R/tpparity.rc; echo "TPPARITY_DONE rc=$1" | tee -a $O; exit "$1"; }
: > $O; echo "tpparity $(date '+%F %T')" | tee -a $O
[ "$(cat $R/tpmake.rc 2>/dev/null)" = 0 ] || fail 2 "tpmake did not finish rc=0"
if pgrep -f "[a]btest.py|[s]erve/server.py|[q]uality_gate.py|[r]eplay_turns.py|[t]une_hipblaslt|[r]ocprof" >/dev/null 2>&1; then fail 3 "box busy"; fi
export PATH=/opt/rocm/core-10.2/bin:$PATH LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib ROCM_PATH=/opt/rocm/core-10.2 HIP_VISIBLE_DEVICES=0
TBL=$D/tpwt/terminal/tools/hip/gfx1100-hipblaslt-100500.txt
cd $B || fail 2 "no $B"
RC=0
STRATA_HIPBLASLT_TUNING=$TBL STRATA_HIPBLASLT_VERBOSE=1 /home/linuxbrew/.linuxbrew/bin/ctest -R '^(tuning_header_arch_family_test|hipblaslt_tuning_test|hip_prefill_hipblaslt_gemm)$' --output-on-failure -j1 2>&1 | tee -a $O
# all three must be listed and Passed (not Skipped, not Not Run)
for t in tuning_header_arch_family_test hipblaslt_tuning_test hip_prefill_hipblaslt_gemm; do
  if grep -q "Test *#[0-9]*: $t \.* *Passed" $O; then echo "PASS $t" | tee -a $O; else echo "FAIL $t (not Passed)" | tee -a $O; RC=1; fi
done
grep -a -E "SKIP|skipp" $O | head -5 | sed 's/^/NOTE /' | tee -a $O
grep -a -m1 -E "hipBLASLt summary launches=" $O | tee -a $O
echo $RC > $R/tpparity.rc; echo "TPPARITY_DONE rc=$RC" | tee -a $O; exit $RC
