#!/bin/sh
# hlatmake.sh (stage hlatmake): builds branch hipb-autotune (origin/hipb-all 6dd7319e4 = dev + hipBLASLt T3 table health + T2 name-keyed V3 tables + T4 extended tuner, + T5 startup autotune, all default OFF)
# on the box against ROCm /opt/rocm/core-10.2 into the NEW dir build-hb-at-102 (targets: strata, tune_hipblaslt and the host unit tests), then runs the three host unit tests on the box CPU.
# NOT RUN (PC session 2026-12-03).  Never touches build-d24*, build-p24*, d24wt, p24wt, any queue.
#   1. refuse when free disk on the box volume < 30 GB (rc 3) or when an engine / test / tuner / build runs (rc 3)
#   2. source: $D/hipb-autotune.bundle (a FULL bundle of branch hipb-autotune, written on the PC and copied to $D by the coordinator) is fetched into $D/wt as refs/heads/hbathead,
#      worktree $D/hbatwt (detached) is checked out at it; the commit is recorded in results/hlatmake-head.txt
#   3. build: the p102_make.sh recipe (the one hl102_make.sh uses: options copied from build-d24/CMakeCache.txt, purity gate, ldd gate), twice, one TARGET each:
#        strata -> $D/build-hb-at-102/strata        tune_hipblaslt -> $D/build-hb-at-102/tune_hipblaslt   (the second call reconfigures in seconds and builds only the tuner)
#   4. unit tests (host, CPU): hipblaslt_names_test, hipblaslt_tuning_test, hipblaslt_policy_test are built with the same build dir and run directly; each must print its ok line.
#      The tuner logic test (terminal/tools/hip/test_tune_logic.cpp) is compiled with the host c++ and run too.
#   5. the T2 / T3 / T4 strings must be in the binaries (grep -a): STRATA_HIPBLASLT_NAMEKEY, STRATA_HIPBLASLT_REPORT in strata; --format and --measure in tune_hipblaslt --help.
# Optional (HB100=1, default OFF): also builds build-hb-100 on ROCm 10.0 with $D/build4.sh (the build-d24 recipe).  NOT cheap: a full engine build, same order as hl102make
#   (ESTIMATE 20-45 min, not measured); only needed for the cross-build name test (V3 table tuned on 10.0, applied by name on 10.2).  The default run does not do it.
# ESTIMATE (NOT measured): 25-55 min (strata 20-45 as hl102make + tuner 2-5 + tests 1-3).  Stage quiet_min 30.
# Output: $D/results/hlatmake.txt (this log is also the stage stdout), hlatmake.rc (0 = all good).  Last line: HLATMAKE_DONE rc=N
D=/home/dan/clone-of-d/pancake-box/leads-test
R=$D/results; mkdir -p "$R"; OUT=$R/hlatmake.txt
B=$D/build-hb-at-102
WT=$D/hbatwt
JOBS=${JOBS:-8}
CM=/home/linuxbrew/.linuxbrew/bin/cmake
RK=/opt/rocm/core-10.2
fail() { echo "ERROR hlatmake: $2" | tee -a "$OUT"; echo "$1" > $R/hlatmake.rc; echo "HLATMAKE_DONE rc=$1" | tee -a "$OUT"; exit "$1"; }
: > "$OUT"
echo "hlatmake $(date '+%F %T')" | tee -a "$OUT"
FREE_GB=$(df -BG "$D" | tail -1 | awk '{gsub("G","",$4); print $4}')
echo "free disk on $D: ${FREE_GB} GB" | tee -a "$OUT"
[ "${FREE_GB:-0}" -ge 30 ] || fail 3 "free disk ${FREE_GB} GB < 30 GB: refusing to build (a full build dir needs several GB; the floor is 30)"
if pgrep -f "[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[c]test|[t]une_hipblaslt|[r]ocprof|[n]inja" >/dev/null 2>&1; then fail 3 "the box is busy (engine / test / tuner / build running): not starting"; fi
[ -f $D/hipb-autotune.bundle ] || fail 2 "no $D/hipb-autotune.bundle (the PC writes it to prep4/hipb-autotune.bundle; the coordinator copies it to $D)"
[ -d $D/wt/.git ] || [ -f $D/wt/.git ] || fail 2 "no git checkout $D/wt (the one d24make / p24make use)"
[ -d $RK/lib ] || fail 2 "no ROCm tree $RK/lib"
[ -f $D/build-d24/CMakeCache.txt ] || fail 2 "no $D/build-d24/CMakeCache.txt (the recipe copies its options)"
[ -f $D/p24wt/bench/results/2026-12-02-arch/p102_make.sh ] || fail 2 "no p102_make.sh (stage p102make recipe)"
# 2. source
git -C $D/wt bundle verify $D/hipb-autotune.bundle >> "$OUT" 2>&1 || fail 2 "bundle does not verify"
git -C $D/wt fetch -q -f $D/hipb-autotune.bundle hipb-autotune:refs/heads/hbathead >> "$OUT" 2>&1 || fail 2 "fetch from the bundle failed"
[ -d $WT ] || git -C $D/wt worktree add -q --detach $WT hbathead >> "$OUT" 2>&1 || fail 2 "cannot add worktree $WT"
git -C $WT checkout -q -f --detach hbathead >> "$OUT" 2>&1 || fail 2 "checkout in $WT failed"
git -C $WT log --oneline -1 | tee $R/hlatmake-head.txt | tee -a "$OUT"
for f in engine/src/prefill/hipblaslt_names.hpp engine/src/prefill/hipblaslt_autotune.hpp engine/src/prefill/hipblaslt_timing.hpp terminal/tools/hip/tune_logic.hpp; do [ -f $WT/$f ] || fail 2 "$f missing in $WT: wrong branch?"; done
grep -q "STRATA_HIPBLASLT_AUTOTUNE" $WT/engine/src/prefill/gemm.cu && grep -q "STRATA_HIPBLASLT_REPORT" $WT/engine/src/prefill/gemm.cu || fail 2 "gemm.cu of $WT lacks the T3 / T5 switches"
# 3. builds (p102_make.sh: one TARGET per call).  A failed target does NOT stop the stage: every target's rc is recorded (results/hlatmake-<target>.rc, 0 = built) and the
#    steps that need only the other target still run.  Overall rc 1 when any part failed, with the line "USABLE: strata=.. tuner=.." naming what can be used.
BAD=0; SRC_OK=0; TUN_OK=0
for T in strata tune_hipblaslt; do
  echo "== build target $T into $B $(date +%T)" | tee -a "$OUT"
  SRC=$WT B=$B REFCACHE=$D/build-d24/CMakeCache.txt TAG=hlatmake-$T TARGET=$T ALLOW_HEAD_DIFF=1 JOBS=$JOBS sh $D/p24wt/bench/results/2026-12-02-arch/p102_make.sh >> "$OUT" 2>&1
  r=$?; echo "target $T rc=$r" | tee -a "$OUT"; echo $r > $R/hlatmake-$T.rc
  [ $r -eq 0 ] || { BAD=1; grep -E "error:|FAILED" $B/build.log 2>/dev/null | head -8 | cut -c1-240 | tee -a "$OUT"; }
  if [ $r -eq 0 ]; then case $T in strata) [ -x $B/strata ] && SRC_OK=1;; tune_hipblaslt) [ -x $B/tune_hipblaslt ] && TUN_OK=1;; esac; fi
done
echo "USABLE: strata=$([ $SRC_OK = 1 ] && echo ok || echo FAILED) tuner=$([ $TUN_OK = 1 ] && echo ok || echo FAILED)" | tee -a "$OUT"
echo $([ $SRC_OK = 1 ] && echo 0 || echo 1) > $R/hlatmake-strata.rc; echo $([ $TUN_OK = 1 ] && echo 0 || echo 1) > $R/hlatmake-tune.rc
export PATH=$RK/bin:$PATH LD_LIBRARY_PATH=$RK/lib ROCM_PATH=$RK HIP_PATH=$RK HIP_VISIBLE_DEVICES=0
# unit-test targets with the same dir (host only; they need a configured dir, which exists once either target configured)
echo "== host unit test targets $(date +%T)" | tee -a "$OUT"
if nice -n 10 $CM --build $B --target hipblaslt_names_test hipblaslt_tuning_test hipblaslt_policy_test hipblaslt_autotune_test -j$JOBS > $B/build-unit.log 2>&1; then
  for t in hipblaslt_names_test hipblaslt_tuning_test hipblaslt_policy_test hipblaslt_autotune_test; do
    exe=$(find $B -maxdepth 3 -name $t -type f | head -1)
    [ -x "$exe" ] || { echo "UNIT $t: no binary" | tee -a "$OUT"; BAD=1; continue; }
    "$exe" > $R/hlatmake-$t.txt 2>&1; r=$?
    echo "UNIT $t rc=$r: $(tail -1 $R/hlatmake-$t.txt)" | tee -a "$OUT"; [ $r -eq 0 ] || BAD=1
  done
else tail -15 $B/build-unit.log | tee -a "$OUT"; echo "unit test targets did not build (see $B/build-unit.log)" | tee -a "$OUT"; BAD=1; fi
CXX=$(command -v c++ || command -v g++ || command -v clang++)
if [ -n "$CXX" ]; then
  $CXX -std=c++17 -I$WT/terminal/tools/hip $WT/terminal/tools/hip/test_tune_logic.cpp -o $B/test_tune_logic > $R/hlatmake-tune_logic-build.txt 2>&1 && $B/test_tune_logic > $R/hlatmake-tune_logic.txt 2>&1; r=$?
  echo "UNIT test_tune_logic rc=$r: $(tail -1 $R/hlatmake-tune_logic.txt 2>/dev/null)" | tee -a "$OUT"; [ $r -eq 0 ] || BAD=1
else echo "UNIT test_tune_logic: no host c++ found (not run)" | tee -a "$OUT"; fi
# 5. the switches are in the binaries that were built
if [ $SRC_OK = 1 ]; then
  for s in STRATA_HIPBLASLT_AUTOTUNE STRATA_HIPBLASLT_AUTOTUNE_BUDGET_S STRATA_HIPBLASLT_NAMEKEY STRATA_HIPBLASLT_REPORT STRATA_HIPBLASLT_HEURISTIC; do
    n=$(grep -a -c "$s" $B/strata); echo "binary $s matches=$n" | tee -a "$OUT"; [ "${n:-0}" -ge 1 ] || BAD=1
  done
fi
if [ $TUN_OK = 1 ]; then
  LD_LIBRARY_PATH=$RK/lib $B/tune_hipblaslt --help 2>&1 | grep -q -- "--format" && LD_LIBRARY_PATH=$RK/lib $B/tune_hipblaslt --help 2>&1 | grep -q -- "--measure" || { echo "tune_hipblaslt --help lacks --format / --measure" | tee -a "$OUT"; BAD=1; TUN_OK=0; echo 1 > $R/hlatmake-tune.rc; }
fi
[ $BAD -eq 0 ] || fail 1 "part failed: strata=$SRC_OK tuner=$TUN_OK (1 = ok; see the lines above; hlatmake-strata.rc / hlatmake-tune.rc say which part is usable)"
# optional 10.0 build
if [ "${HB100:-0}" = 1 ]; then
  [ -f $D/build4.sh ] || fail 2 "HB100=1 but no $D/build4.sh"
  echo "== HB100=1: build-hb-100 on ROCm 10.0 $(date +%T)" | tee -a "$OUT"
  sh $D/build4.sh $WT $D/build-hb-100 ON >> "$OUT" 2>&1 || fail 1 "build-hb-100 failed"
  [ -x $D/build-hb-100/strata ] || fail 1 "build-hb-100/strata missing"
fi
echo 0 > $R/hlatmake.rc
echo "HLATMAKE_DONE rc=0" | tee -a "$OUT"; exit 0
