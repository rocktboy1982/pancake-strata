#!/bin/sh
# nb_parity102.sh (stage nbparity102; nb102 copy of tablepromo/tpparity.sh, the gate the old tpscreen reads as tpparity.rc): the repo tests that cover the hipBLASLt table, on build-pos27-102 (10.2 libs).  NOT RUN.
#   rc file: results/nbparity-pos27-102.rc (rd_patch of nb102 maps tpparity.rc to it).  Table under test = the 73-row file of pos27wt.  ESTIMATE (not measured): 1-3 min.
#   tuning_header_arch_family_test   header / arch-family / V1+V2 version rule (host)         hipblaslt_tuning_test   table parser, gfx1103 cwsr guard (host)
#   hip_prefill_hipblaslt_gemm       GPU: Gemm with the table vs hipBLASEx on bf16 N48 K2560 ldy96 T4096 and f16 N512 K2560 ldy512 T4096 (rows exist in the 73-row table); SKIPs without STRATA_HIPBLASLT_TUNING
D=${NB_D:-/home/dan/clone-of-d/pancake-box/leads-test}
R=$D/results; O=$R/nbparity-pos27-102.txt; B=$D/build-pos27-102; RCF=$R/nbparity-pos27-102.rc
fail() { echo "ERROR nbparity102: $2" | tee -a $O; echo "$1" > $RCF; echo "NBPARITY102_DONE rc=$1" | tee -a $O; exit "$1"; }
: > $O; echo "nbparity102 $(date '+%F %T')" | tee -a $O
[ "$(cat $R/nbmake-pos27-102.rc 2>/dev/null)" = 0 ] || fail 2 "nbmake-pos27-102 did not finish rc=0"
if pgrep -f "[a]btest.py|[s]erve/server.py|[q]uality_gate.py|[r]eplay_turns.py|[t]une_hipblaslt|[r]ocprof" >/dev/null 2>&1; then fail 3 "box busy"; fi
export PATH=/opt/rocm/core-10.2/bin:$PATH LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib ROCM_PATH=/opt/rocm/core-10.2 HIP_VISIBLE_DEVICES=0
TBL=$D/pos27wt/terminal/tools/hip/gfx1100-hipblaslt-100500.txt
[ -f "$TBL" ] && [ -x "$B/strata" ] || fail 2 "no table $TBL or no $B/strata"
cd $B || fail 2 "no $B"
RC=0
STRATA_HIPBLASLT_TUNING=$TBL STRATA_HIPBLASLT_VERBOSE=1 /home/linuxbrew/.linuxbrew/bin/ctest -R '^(tuning_header_arch_family_test|hipblaslt_tuning_test|hip_prefill_hipblaslt_gemm)$' --output-on-failure -j1 2>&1 | tee -a $O
# all three must be listed and Passed (not Skipped, not Not Run)
for t in tuning_header_arch_family_test hipblaslt_tuning_test hip_prefill_hipblaslt_gemm; do
  if grep -q "Test *#[0-9]*: $t \.* *Passed" $O; then echo "PASS $t" | tee -a $O; else echo "FAIL $t (not Passed)" | tee -a $O; RC=1; fi
done
grep -a -E "SKIP|skipp" $O | head -5 | sed 's/^/NOTE /' | tee -a $O
grep -a -m1 -E "hipBLASLt summary launches=" $O | tee -a $O
echo $RC > $RCF; echo "NBPARITY102_DONE rc=$RC" | tee -a $O; exit $RC
