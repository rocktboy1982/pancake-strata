#!/bin/sh
# dm_unit.sh (stage dmdunit): the GPU parity test of the dm-disp build (needs the card alone), ROCm 10.2.  NOT RUN (PC session 2026-12-03).
# Runs build-dm-disp's hip_prefill_wmma_gemm_parity: the existing f16 / bf16 generic WMMA cases and the pf variants (memcmp against the default launch), PLUS the new run_pf_bf16 cases:
# the BF16 dense kernel pfg::kernel_bk64_bf16 against the double-precision CPU reference (1e-4 relative) and the generic bf16 WMMA kernel, the guard floats / ldy padding untouched, and the shapes
# it must decline (T < 64, N < 1024, K % 64, beta 0.5, ldx % 8, ldx < K, ldy < N).  rc 77 = no matrix cores (test says SKIP: a failure here, the card is a 7900 XT).
# Needs: stage dmdmake done with results/dmdmake-parity.rc = 0.   ESTIMATE (not measured): 1-4 min (the CPU reference loops over 2200 x 2560 x 320 samples).
# Output: results/dmd/dmdunit.txt, dmdunit.rc.  The proof lines: "pf bf16 gemm: N shapes within 1e-4 of the double reference, 0 failures" and "WMMA GEMM parity OK".  Last line DMUNIT_DONE rc=N
D=/home/dan/clone-of-d/pancake-box/leads-test; B=$D/build-dm-disp; RES=$D/results/dmd; OUT=$RES/dmdunit.txt; RK=/opt/rocm/core-10.2
mkdir -p "$RES"; : > "$OUT"
fail() { echo "ERROR dmdunit: $2" | tee -a "$OUT"; echo "$1" > $RES/dmdunit.rc; echo "DMUNIT_DONE rc=$1" | tee -a "$OUT"; exit "$1"; }
[ "$(cat $D/results/dmdmake-parity.rc 2>/dev/null)" = 0 ] || fail 2 "dmdmake: the parity target did not build (results/dmdmake-parity.rc is not 0)"
PE=$(find $B -maxdepth 3 -name hip_prefill_wmma_gemm_parity -type f | head -1)
[ -x "$PE" ] || fail 2 "no hip_prefill_wmma_gemm_parity under $B"
if pgrep -f "[a]btest.py|[s]trata --serve|[q]uality_gate.py|[t]ask_gate.py|[t]une_hipblaslt|[r]ocprof|[s]erve/server.py|[h]l_h2h|[d]m_h2h" >/dev/null 2>&1; then fail 3 "the box is busy"; fi
export PATH=$RK/bin:$PATH LD_LIBRARY_PATH=$RK/lib ROCM_PATH=$RK HIP_PATH=$RK HIP_VISIBLE_DEVICES=0
echo "dmdunit $(date '+%F %T') $PE" | tee -a "$OUT"
timeout -k 30 900 "$PE" >> "$OUT" 2>&1; rc=$?
echo "parity rc=$rc" | tee -a "$OUT"
grep -a -q "pf bf16 gemm: [0-9]* shapes within 1e-4 of the double reference, 0 failures" "$OUT" || { [ $rc -eq 0 ] && rc=4; echo "MISSING: the new pf bf16 proof line (the test binary is not the dm-disp one, or a case failed)" | tee -a "$OUT"; }
[ $rc -eq 0 ] || fail $rc "hip_prefill_wmma_gemm_parity rc=$rc (77 = skipped, anything else = a failed case: read $OUT)"
echo 0 > $RES/dmdunit.rc; echo "DMUNIT_DONE rc=0" | tee -a "$OUT"; exit 0
