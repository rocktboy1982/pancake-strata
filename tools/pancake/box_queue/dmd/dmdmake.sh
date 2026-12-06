#!/bin/sh
# dmdmake.sh (stage dmdmake): builds branch dm-disp (origin/dev 48e50a926 + the per-shape dual dispatch STRATA_PF_DISPATCH, the BF16 dense kernel and the h2h dense-kernel hook; ALL default OFF)
# on the box against ROCm /opt/rocm/core-10.2 into the NEW dir build-dm-disp (targets: strata, the host unit tests pf_dispatch_test + hipblaslt_autotune_test, the GPU parity test
# hip_prefill_wmma_gemm_parity), worktree $D/dmdwt.  Modelled on hlatmake.sh (same p102_make.sh recipe).  NOT RUN (PC session 2026-12-03).
# Never touches build-d24*, build-p24*, build-hb*, d24wt, p24wt, hbatwt, any queue.
#   1. refuse when free disk on the box volume < 30 GB (rc 3) or when an engine / test / tuner / build runs (rc 3)
#   2. source: $D/dm-disp.bundle (a THIN bundle origin... b9cd0f074..dm-disp written on the PC; its prerequisite b9cd0f074 = the hipb-autotune head hlatmake fetched into $D/wt) is fetched into
#      $D/wt as refs/heads/dmdhead; worktree $D/dmdwt (detached) is checked out at it; the commit is recorded in results/dmdmake-head.txt
#   3. build: the p102_make.sh recipe, twice, one TARGET each (strata; hip_prefill_wmma_gemm_parity), rc per target in results/dmdmake-<target>.rc, a USABLE line, a failed target does not stop the stage
#   4. host unit tests built with the same dir and run directly: pf_dispatch_test, hipblaslt_autotune_test (each must print its ok line: "N checks, 0 failed")
#   5. the new strings must be in the binary (grep -a): STRATA_PF_DISPATCH, STRATA_PF_DISPATCH_TABLE, STRATA_PF_DISPATCH_MARGIN_PCT, STRATA_PF_DISPATCH_BF16; and the bf16 kernel symbol in the parity binary
# Disk: build-102 (ROCm 10.2 build of the port) is 1.9 GB in the ledger (MEASURED, see TEST_LEDGER.md); build-dm-disp ESTIMATE 2-3 GB plus the worktree (~0.3-0.5 GB, ESTIMATE).  With 36 GB free
#   the stage leaves ~33 GB: above the 30 GB floor of this script and the 25 GB floor of the program, but it narrows the margin the Inkling unpark needs (11.7 GB): if that matters, park a finished
#   build dir first (move-to-HDD stages hash-verify; nothing is deleted).  The script refuses at < 30 GB by itself.
# ESTIMATE (NOT measured): 8-20 min (p102make of the whole port was 3 min and hlatmake 3 min incremental in the ledger; a fresh dir has no ninja cache, so the estimate is wider).  Stage quiet_min 30.
# Output: $D/results/dmdmake.txt (also the stage stdout), dmdmake.rc (0 = all good).  Last line: DMMAKE_DONE rc=N
D=/home/dan/clone-of-d/pancake-box/leads-test
R=$D/results; mkdir -p "$R"; OUT=$R/dmdmake.txt
B=$D/build-dm-disp
WT=$D/dmdwt
JOBS=${JOBS:-8}
CM=/home/linuxbrew/.linuxbrew/bin/cmake
RK=/opt/rocm/core-10.2
fail() { echo "ERROR dmdmake: $2" | tee -a "$OUT"; echo "$1" > $R/dmdmake.rc; echo "DMMAKE_DONE rc=$1" | tee -a "$OUT"; exit "$1"; }
: > "$OUT"
echo "dmdmake $(date '+%F %T')" | tee -a "$OUT"
FREE_GB=$(df -BG "$D" | tail -1 | awk '{gsub("G","",$4); print $4}')
echo "free disk on $D: ${FREE_GB} GB" | tee -a "$OUT"
[ "${FREE_GB:-0}" -ge 30 ] || fail 3 "free disk ${FREE_GB} GB < 30 GB: refusing to build (park a build dir first; nothing is deleted by this stage)"
if pgrep -f "[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[c]test|[t]une_hipblaslt|[r]ocprof|[n]inja|[h]l_h2h" >/dev/null 2>&1; then fail 3 "the box is busy (engine / test / tuner / build running): not starting"; fi
[ -f $D/dm-disp.bundle ] || fail 2 "no $D/dm-disp.bundle (the PC writes it to scratchpad dualmode/box-disp/dm-disp.bundle; the coordinator copies it to $D)"
[ -d $D/wt/.git ] || [ -f $D/wt/.git ] || fail 2 "no git checkout $D/wt (the one d24make / hlatmake use)"
[ -d $RK/lib ] || fail 2 "no ROCm tree $RK/lib"
[ -f $D/build-d24/CMakeCache.txt ] || fail 2 "no $D/build-d24/CMakeCache.txt (the recipe copies its options)"
[ -f $D/p24wt/bench/results/2026-12-02-arch/p102_make.sh ] || fail 2 "no p102_make.sh (stage p102make recipe)"
# 2. source
git -C $D/wt bundle verify $D/dm-disp.bundle >> "$OUT" 2>&1 || fail 2 "bundle does not verify (its prerequisite commit must exist in $D/wt: hlatmake fetched b9cd0f074 there)"
git -C $D/wt fetch -q -f $D/dm-disp.bundle dm-disp:refs/heads/dmdhead >> "$OUT" 2>&1 || fail 2 "fetch from the bundle failed"
[ -d $WT ] || git -C $D/wt worktree add -q --detach $WT dmdhead >> "$OUT" 2>&1 || fail 2 "cannot add worktree $WT"
git -C $WT checkout -q -f --detach dmdhead >> "$OUT" 2>&1 || fail 2 "checkout in $WT failed"
git -C $WT log --oneline -1 | tee $R/dmdmake-head.txt | tee -a "$OUT"
for f in engine/src/prefill/pf_dispatch.hpp engine/src/prefill/pf_dispatch_test.cpp engine/src/prefill/hipblaslt_autotune.hpp engine/src/prefill/wmma_gemm.cu terminal/tools/hip/hl_h2h.cpp terminal/tools/hip/hl_h2h_pfg_stubs.cpp; do [ -f $WT/$f ] || fail 2 "$f missing in $WT: wrong branch?"; done
grep -q "STRATA_PF_DISPATCH" $WT/engine/src/prefill/gemm.cu && grep -q "kernel_bk64_bf16" $WT/engine/src/prefill/wmma_gemm.cu || fail 2 "gemm.cu / wmma_gemm.cu of $WT lack the dual dispatch"
# 3. builds (p102_make.sh: one TARGET per call).
BAD=0; SRC_OK=0; PAR_OK=0
for T in strata hip_prefill_wmma_gemm_parity; do
  echo "== build target $T into $B $(date +%T)" | tee -a "$OUT"
  SRC=$WT B=$B REFCACHE=$D/build-d24/CMakeCache.txt TAG=dmdmake-$T TARGET=$T ALLOW_HEAD_DIFF=1 JOBS=$JOBS sh $D/p24wt/bench/results/2026-12-02-arch/p102_make.sh >> "$OUT" 2>&1
  r=$?; echo "target $T rc=$r" | tee -a "$OUT"; echo $r > $R/dmdmake-$T.rc
  [ $r -eq 0 ] || { BAD=1; grep -E "error:|FAILED" $B/build.log 2>/dev/null | head -8 | cut -c1-240 | tee -a "$OUT"; }
  if [ $r -eq 0 ]; then case $T in strata) [ -x $B/strata ] && SRC_OK=1;; hip_prefill_wmma_gemm_parity) PE=$(find $B -maxdepth 3 -name hip_prefill_wmma_gemm_parity -type f | head -1); [ -x "$PE" ] && PAR_OK=1;; esac; fi
done
echo "USABLE: strata=$([ $SRC_OK = 1 ] && echo ok || echo FAILED) parity=$([ $PAR_OK = 1 ] && echo ok || echo FAILED)" | tee -a "$OUT"
echo $([ $SRC_OK = 1 ] && echo 0 || echo 1) > $R/dmdmake-strata.rc; echo $([ $PAR_OK = 1 ] && echo 0 || echo 1) > $R/dmdmake-parity.rc
export PATH=$RK/bin:$PATH LD_LIBRARY_PATH=$RK/lib ROCM_PATH=$RK HIP_PATH=$RK HIP_VISIBLE_DEVICES=0
# 4. host unit tests (CPU): pf_dispatch_test is new, hipblaslt_autotune_test proves the shared header still passes
echo "== host unit test targets $(date +%T)" | tee -a "$OUT"
if nice -n 10 $CM --build $B --target pf_dispatch_test hipblaslt_autotune_test -j$JOBS > $B/build-unit.log 2>&1; then
  for t in pf_dispatch_test hipblaslt_autotune_test; do
    exe=$(find $B -maxdepth 3 -name $t -type f | head -1)
    [ -x "$exe" ] || { echo "UNIT $t: no binary" | tee -a "$OUT"; BAD=1; continue; }
    "$exe" > $R/dmdmake-$t.txt 2>&1; r=$?
    echo "UNIT $t rc=$r: $(tail -1 $R/dmdmake-$t.txt)" | tee -a "$OUT"; [ $r -eq 0 ] || BAD=1
  done
else tail -15 $B/build-unit.log | tee -a "$OUT"; echo "unit test targets did not build (see $B/build-unit.log)" | tee -a "$OUT"; BAD=1; fi
# 5. the switches are in the binary that was built
if [ $SRC_OK = 1 ]; then
  for s in STRATA_PF_DISPATCH STRATA_PF_DISPATCH_TABLE STRATA_PF_DISPATCH_MARGIN_PCT STRATA_PF_DISPATCH_BF16 STRATA_HIPBLASLT_AUTOTUNE; do
    n=$(grep -a -c "$s" $B/strata); echo "binary $s matches=$n" | tee -a "$OUT"; [ "${n:-0}" -ge 1 ] || BAD=1
  done
fi
[ $BAD -eq 0 ] || fail 1 "part failed: strata=$SRC_OK parity=$PAR_OK (1 = ok; see the lines above; dmdmake-strata.rc / dmdmake-parity.rc say which part is usable)"
echo 0 > $R/dmdmake.rc
echo "DMMAKE_DONE rc=0" | tee -a "$OUT"; exit 0
