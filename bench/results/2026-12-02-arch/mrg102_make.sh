#!/bin/sh
# mrg102_make.sh (stage m102make): the SAME source tree as build-mrg, built against ROCm /opt/rocm/core-10.2 into the NEW dir build-102.  Box job, NOT RUN (PC session 2026-12-02).
# Modelled on mrg_make.sh / mrg_make3.sh (full build, tests ON, the flags of build4.sh) with these deliberate differences:
#   * NO git fetch / worktree / checkout: it builds $D/mrgwt as it stands (mrg_make3.sh left mrgwt on mrghead); the commit is recorded and compared with the last mrgmake*-head.txt
#   * ROCM=/opt/rocm/core-10.2 for PATH, LD_LIBRARY_PATH, ROCM_PATH, HIP_PATH, CMAKE_PREFIX_PATH, hip_DIR, hipblaslt_DIR (and every other *_DIR of build-mrg's cache that names core-10.0)
#     and the HIP compiler $ROCM/lib/llvm/bin/clang++ (LLVM 24 against build-mrg's LLVM 23)
#   * no symlink build-hip (build-mrg keeps it), no spec copy (the sync tar carries the specs)
#   * after configure a purity gate: any core-10.0 string left in build-102/CMakeCache.txt or build.ninja stops the job (ERROR, rc 4)
#   * after the build: log, exit code, sha256 of strata, ldd with the 10.2 library path (every ROCm library must resolve under core-10.2, else rc 5)
#     (the per-kernel VGPR / spill dump of both binaries is the separate stage m102res, kres.sh)
# Writes: $D/build-102/{configure.log,build.log}, $D/results/m102make-head.txt, m102make.rc, m102make.sha256, m102make-ldd.txt, m102make-failed-targets.txt.  Last line: M102MAKE_DONE rc=N
# Parameters (environment): ALLOW_HEAD_DIFF=1 builds even when mrgwt's head differs from the last mrgmake*-head.txt.  JOBS (default 8).
D=/home/dan/clone-of-d/pancake-box/leads-test
R=/opt/rocm/core-10.2
SRC=$D/mrgwt
B=$D/build-102
RES=$D/results
CM=/home/linuxbrew/.linuxbrew/bin/cmake
NINJA=/home/dan/clone-of-d/src/Strata/.venv/bin/ninja
JOBS=${JOBS:-8}
mkdir -p $RES
fail() { echo "ERROR m102make: $2"; echo "$1" > $RES/m102make.rc; echo "M102MAKE_DONE rc=$1"; exit "$1"; }
[ -d $R/lib ] || fail 2 "no ROCm tree $R/lib"
[ -x $R/lib/llvm/bin/clang++ ] || fail 2 "no compiler $R/lib/llvm/bin/clang++"
[ -d $SRC/engine ] || fail 2 "no source tree $SRC/engine (the mrgwt worktree)"
[ -f $D/build-mrg/CMakeCache.txt ] || fail 2 "no build-mrg/CMakeCache.txt (read only: the *_DIR entries are taken from it)"
if pgrep -f "[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[c]test|[t]une_hipblaslt|[r]ocprof" >/dev/null 2>&1; then fail 3 "the box is busy (engine / test / tuner running): not starting"; fi
# the source: record, do not change
HEAD=$(git -C $SRC rev-parse HEAD) || fail 2 "mrgwt is not a git checkout"
git -C $SRC log --oneline -1 > $RES/m102make-head.txt; cat $RES/m102make-head.txt
DIRTY=$(git -C $SRC status --porcelain --untracked-files=no | head -5)
[ -z "$DIRTY" ] || echo "WARN: tracked files of mrgwt differ from HEAD (build-mrg may not equal HEAD): $DIRTY"
LAST=$(ls -t $RES/mrgmake*-head.txt 2>/dev/null | grep -v m102make | head -1)
if [ -n "$LAST" ]; then
  LH=$(awk '{print $1}' "$LAST" | head -1)
  case "$HEAD" in
    "$LH"*) echo "head check: mrgwt HEAD $HEAD matches $(basename $LAST) ($LH)";;
    *) echo "WARN: mrgwt HEAD $HEAD differs from $(basename $LAST) ($LH): build-mrg and build-102 would NOT be the same commit"; [ "${ALLOW_HEAD_DIFF:-0}" = 1 ] || fail 6 "head differs from the build-mrg head (set ALLOW_HEAD_DIFF=1 to build anyway)";;
  esac
else
  echo "WARN: no results/mrgmake*-head.txt: the build-mrg commit cannot be compared"
fi
# every ROCm path of the configuration comes from core-10.2
export PATH=$R/bin:$PATH LD_LIBRARY_PATH=$R/lib ROCM_PATH=$R HIP_PATH=$R HIP_VISIBLE_DEVICES=0
cache() { grep "^$1:" $D/build-mrg/CMakeCache.txt | head -1 | cut -d= -f2-; }
swap() { printf '%s' "$1" | sed "s#/opt/rocm/core-10\.0#$R#g"; }
HIPDIR=$(swap "$(cache hip_DIR)")
HLTDIR=$(swap "$(cache hipblaslt_DIR)")
[ -f "$HIPDIR/hip-config.cmake" ] || HIPDIR=$(dirname "$(find $R -name hip-config.cmake 2>/dev/null | head -1)")
[ -f "$HLTDIR/hipblaslt-config.cmake" ] || HLTDIR=$(dirname "$(find $R -name hipblaslt-config.cmake 2>/dev/null | head -1)")
[ -f "$HIPDIR/hip-config.cmake" ] || fail 2 "no hip-config.cmake under $R"
[ -f "$HLTDIR/hipblaslt-config.cmake" ] || fail 2 "no hipblaslt-config.cmake under $R"
echo "hip_DIR=$HIPDIR  hipblaslt_DIR=$HLTDIR"
EXTRA=""
for n in $(grep -E "^[A-Za-z0-9_+-]+_DIR:[A-Z]+=/opt/rocm/core-10\.0" $D/build-mrg/CMakeCache.txt | cut -d: -f1 | sort -u); do
  case "$n" in hip_DIR|hipblaslt_DIR) continue;; esac
  nd=$(swap "$(cache $n)")
  if [ -d "$nd" ]; then EXTRA="$EXTRA -D$n=$nd"; echo "  also $n=$nd"; else echo "  skipped $n (no $nd in 10.2: left to find_package)"; fi
done
mkdir -p $B
echo "configure start $(date +%T)"
# shellcheck disable=SC2086
$CM -S $SRC/engine -B $B -G Ninja -DCMAKE_MAKE_PROGRAM=$NINJA -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG" "-DCMAKE_HIP_FLAGS_RELEASE=-O3 -DNDEBUG" \
  -DSTRATA_AMD_COMMUNITY_TUNING=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_WINDOW_MAX_T=16 -DSTRATA_BUILD_TESTS=ON -DSTRATA_BUILD_CONVERSATION_TESTS=ON -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=$R \
  -Dhip_DIR=$HIPDIR -Dhipblaslt_DIR=$HLTDIR $EXTRA > $B/configure.log 2>&1 || { tail -20 $B/configure.log; fail 1 "configure failed (see $B/configure.log)"; }
LEAK=$(grep -n "core-10\.0" $B/CMakeCache.txt $B/build.ninja 2>/dev/null | head -8)
if [ -n "$LEAK" ]; then echo "$LEAK"; fail 4 "purity gate: core-10.0 still named in the build-102 configuration (lines above)"; fi
echo "purity gate OK: no core-10.0 in CMakeCache.txt / build.ninja"
grep -E "^(CMAKE_PREFIX_PATH|CMAKE_HIP_COMPILER|hip_DIR|hipblaslt_DIR|ROCM_PATH)[:=]" $B/CMakeCache.txt | head
echo "build start $(date +%T)"; T0=$(date +%s)
nice -n 10 $CM --build $B -j$JOBS -- -k 0 > $B/build.log 2>&1
rc=$?
echo "BUILD_RC=$rc"
grep -E "error:|^FAILED|undefined (reference|symbol)" $B/build.log | head -40 | cut -c1-260
echo "m102make build rc=$rc duration $(( $(date +%s) - T0 )) s (end $(date +%T))"
grep -E "^FAILED" $B/build.log | sed -E "s/^FAILED: //" | cut -c1-140 | sort -u | head -40 > $RES/m102make-failed-targets.txt; echo "failed targets: $(wc -l < $RES/m102make-failed-targets.txt)"; cat $RES/m102make-failed-targets.txt
[ $rc -eq 0 ] || fail 1 "build failed (build.log, failed targets above)"
[ -x $B/strata ] || fail 1 "build-102/strata does not exist after the build"
ls -l --time-style=+%F_%T $B/strata | cut -c1-120
sha256sum $B/strata | tee $RES/m102make.sha256
# runtime check: what the binary resolves with the 10.2 library path (the path comes from the shell variable, not typed)
ldd $B/strata > $RES/m102make-ldd.txt 2>&1
BAD=0
for lib in libamdhip64 libhipblaslt libhipblas libhsa-runtime64 librocblas libamd_comgr; do
  line=$(grep "$lib" $RES/m102make-ldd.txt | head -1)
  [ -n "$line" ] || { echo "ldd: $lib not linked"; continue; }
  p=$(echo "$line" | awk '{print $3}'); rp=$(readlink -f "$p" 2>/dev/null)
  case "$rp" in "$R"/*) echo "ldd OK   $lib -> $rp";; *) echo "ldd WRONG $lib -> $rp (not under $R)"; BAD=1;; esac
done
echo "hipBLASLt files in $R/lib: $(ls $R/lib | grep -E '^libhipblaslt\.so' | tr '\n' ' ')"
echo "libamdhip64 in $R/lib: $(ls $R/lib | grep -E '^libamdhip64\.so' | tr '\n' ' ')"
echo "(for the record, build-mrg with the 10.0 path:)"
( LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib ldd $D/build-mrg/strata 2>&1 | grep -E "amdhip64|hipblaslt|rocblas" | head -5 )
[ $BAD -eq 0 ] || fail 5 "the binary resolves a ROCm library outside $R with the 10.2 library path (see $RES/m102make-ldd.txt; the system libamdhip64.so.7 of /usr/lib/x86_64-linux-gnu is a ROCm 7.1 runtime)"
echo 0 > $RES/m102make.rc
echo "M102MAKE_DONE rc=0"
exit 0
