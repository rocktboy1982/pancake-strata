#!/bin/sh
# p102_make.sh (stage p102make): the v0.2.24 port tree $D/p24wt built against ROCm /opt/rocm/core-10.2 into the NEW dir build-p24-102.  Box job, NOT RUN (PC session 2026-12-02, branch dev-r102).
# Adapted from mrg102_make.sh (same recipe, same two gates) to the port:
#   * NO git fetch / checkout: it builds $D/p24wt as it stands; the commit is recorded and compared with the last results/*p24*head*.txt that exists (WARN only when none exists)
#   * the configuration is NOT typed here: every STRATA_* BOOL / STRING option and the *_FLAGS_RELEASE of build-p24/CMakeCache.txt (the dir build4.sh made) are copied, so build-p24-102 differs from build-p24
#     only in ROCm (core-10.2: PATH, LD_LIBRARY_PATH, ROCM_PATH, HIP_PATH, CMAKE_PREFIX_PATH, hip_DIR, hipblaslt_DIR, every other *_DIR that names core-10.0, the HIP compiler $ROCM/lib/llvm/bin/clang++)
#     and in STRATA_BUILD_TESTS=ON (forced: p102tests needs ctest).  Fallback when a key is missing from the cache: the flags of mrg102_make.sh.
#   * purity gate (rc 4): a core-10.0 string left in build-p24-102/CMakeCache.txt or build.ninja;  ldd gate (rc 5): a ROCm library of the binary that resolves outside core-10.2 with the 10.2 library path
#   * does not touch build-p24, p24wt, env-p24.sh
# Writes: $B/{configure.log,build.log}, $D/results/${TAG}-head.txt, ${TAG}.rc, ${TAG}.sha256, ${TAG}-ldd.txt, ${TAG}-failed-targets.txt, ${TAG}-config.txt (the options taken from build-p24).  Last line: P102MAKE_DONE rc=N
# Parameters (environment; the defaults are the stage p102make):
#   ALLOW_HEAD_DIFF=1  build although the head differs from the last *p24*head*.txt      JOBS (default 8)
#   SRC (default $D/p24wt)  B (default $D/build-p24-102)  TAG (default p102make)  REFCACHE (default $D/build-p24/CMakeCache.txt)
#   HIPDEFS   extra HIP / C++ definitions, e.g. "-DSTRATA_GRWN_SCALAR_XS=1" (used by p102_xs.sh only; unset for the stage)
#   TARGET    build only this target (default: all; p102_xs.sh builds only hip_prefill_gr_write_norm_parity)
D=/home/dan/clone-of-d/pancake-box/leads-test
R=/opt/rocm/core-10.2
SRC=${SRC:-$D/p24wt}
B=${B:-$D/build-p24-102}
TAG=${TAG:-p102make}
REFCACHE=${REFCACHE:-$D/build-p24/CMakeCache.txt}
CM=/home/linuxbrew/.linuxbrew/bin/cmake
NINJA=/home/dan/clone-of-d/src/Strata/.venv/bin/ninja
JOBS=${JOBS:-8}
RES=$D/results
mkdir -p $RES
fail() { echo "ERROR $TAG: $2"; echo "$1" > $RES/$TAG.rc; echo "P102MAKE_DONE rc=$1"; exit "$1"; }
[ -d $R/lib ] || fail 2 "no ROCm tree $R/lib"
[ -x $R/lib/llvm/bin/clang++ ] || fail 2 "no compiler $R/lib/llvm/bin/clang++"
[ -d $SRC/engine ] || fail 2 "no source tree $SRC/engine"
[ -f $REFCACHE ] || fail 2 "no $REFCACHE (read only: the options and the *_DIR entries are taken from it; build build-p24 first with build4.sh)"
if pgrep -f "[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[c]test|[t]une_hipblaslt|[r]ocprof" >/dev/null 2>&1; then fail 3 "the box is busy (engine / test / tuner running): not starting"; fi
# the source: record, do not change
HEAD=$(git -C $SRC rev-parse HEAD) || fail 2 "$SRC is not a git checkout"
git -C $SRC log --oneline -1 > $RES/$TAG-head.txt; cat $RES/$TAG-head.txt
DIRTY=$(git -C $SRC status --porcelain --untracked-files=no | head -5)
[ -z "$DIRTY" ] || echo "WARN: tracked files of $SRC differ from HEAD (build-p24 may not equal HEAD): $DIRTY"
LAST=$(ls -t $RES/*p24*head*.txt 2>/dev/null | grep -v "$TAG-head" | head -1)
if [ -n "$LAST" ]; then
  LH=$(awk '{print $1}' "$LAST" | head -1)
  case "$HEAD" in
    "$LH"*) echo "head check: $SRC HEAD $HEAD matches $(basename $LAST) ($LH)";;
    *) echo "WARN: $SRC HEAD $HEAD differs from $(basename $LAST) ($LH): build-p24 and $(basename $B) may NOT be the same commit"; [ "${ALLOW_HEAD_DIFF:-0}" = 1 ] || fail 6 "head differs from the recorded build-p24 head (set ALLOW_HEAD_DIFF=1 to build anyway)";;
  esac
else
  echo "WARN: no results/*p24*head*.txt: the build-p24 commit cannot be compared (build-p24 is newer than p24wt's HEAD? check: ls -l --time-style=full-iso $D/build-p24/strata, git -C $SRC log -1 --format=%cd)"
fi
# every ROCm path of the configuration comes from core-10.2
export PATH=$R/bin:$PATH LD_LIBRARY_PATH=$R/lib ROCM_PATH=$R HIP_PATH=$R HIP_VISIBLE_DEVICES=0
cache() { grep "^$1:" $REFCACHE | head -1 | cut -d= -f2-; }
swap() { printf '%s' "$1" | sed "s#/opt/rocm/core-10\.0#$R#g"; }
HIPDIR=$(swap "$(cache hip_DIR)")
HLTDIR=$(swap "$(cache hipblaslt_DIR)")
[ -f "$HIPDIR/hip-config.cmake" ] || HIPDIR=$(dirname "$(find $R -name hip-config.cmake 2>/dev/null | head -1)")
[ -f "$HLTDIR/hipblaslt-config.cmake" ] || HLTDIR=$(dirname "$(find $R -name hipblaslt-config.cmake 2>/dev/null | head -1)")
[ -f "$HIPDIR/hip-config.cmake" ] || fail 2 "no hip-config.cmake under $R"
[ -f "$HLTDIR/hipblaslt-config.cmake" ] || fail 2 "no hipblaslt-config.cmake under $R"
echo "hip_DIR=$HIPDIR  hipblaslt_DIR=$HLTDIR"
EXTRA=""
for n in $(grep -E "^[A-Za-z0-9_+-]+_DIR:[A-Z]+=/opt/rocm/core-10\.0" $REFCACHE | cut -d: -f1 | sort -u); do
  case "$n" in hip_DIR|hipblaslt_DIR) continue;; esac
  nd=$(swap "$(cache $n)")
  if [ -d "$nd" ]; then EXTRA="$EXTRA -D$n=$nd"; echo "  also $n=$nd"; else echo "  skipped $n (no $nd in 10.2: left to find_package)"; fi
done
# the build options of build-p24 (every STRATA_* BOOL / STRING; a value that names core-10.0 is not copied: the purity gate would stop it)
OPTS=""; : > $RES/$TAG-config.txt
for n in $(grep -E "^STRATA_[A-Za-z0-9_]+:(BOOL|STRING)=" $REFCACHE | cut -d: -f1 | sort -u); do
  v=$(cache $n)
  case "$v" in *core-10.0*) echo "  not copied $n=$v (names core-10.0)"; continue;; esac
  case "$n" in STRATA_BUILD_TESTS) continue;; esac
  OPTS="$OPTS -D$n=$v"; echo "$n=$v" >> $RES/$TAG-config.txt
done
OPTS="$OPTS -DSTRATA_BUILD_TESTS=ON"
echo "options copied from build-p24: $(wc -l < $RES/$TAG-config.txt) (list: $RES/$TAG-config.txt); STRATA_BUILD_TESTS forced ON"
CXXF=$(cache CMAKE_CXX_FLAGS_RELEASE); HIPF=$(cache CMAKE_HIP_FLAGS_RELEASE)
[ -n "$CXXF" ] || CXXF="-O3 -DNDEBUG"; [ -n "$HIPF" ] || HIPF="-O3 -DNDEBUG"
ARCHS=$(cache CMAKE_HIP_ARCHITECTURES); [ -n "$ARCHS" ] || ARCHS=gfx1100
BT=$(cache CMAKE_BUILD_TYPE); [ -n "$BT" ] || BT=Release
# fallback flags of mrg102_make.sh when build-p24 does not carry them
for kv in STRATA_AMD_COMMUNITY_TUNING=ON STRATA_NATIVE_EXPERTS=ON STRATA_WINDOW_MAX_T=16 STRATA_BUILD_CONVERSATION_TESTS=ON STRATA_ENABLE_HIP=ON STRATA_ENABLE_CUDA=OFF; do
  k=${kv%%=*}; case "$OPTS" in *"-D$k="*) ;; *) OPTS="$OPTS -D$kv"; echo "  fallback -D$kv (not in build-p24's cache)";; esac
done
echo "CMAKE_BUILD_TYPE=$BT CXX_FLAGS_RELEASE='$CXXF' HIP_FLAGS_RELEASE='$HIPF' HIPDEFS='${HIPDEFS:-}' ARCH=$ARCHS" | tee -a $RES/$TAG-config.txt
mkdir -p $B
echo "configure start $(date +%T)"
# shellcheck disable=SC2086
$CM -S $SRC/engine -B $B -G Ninja -DCMAKE_MAKE_PROGRAM=$NINJA -DCMAKE_BUILD_TYPE=$BT "-DCMAKE_CXX_FLAGS_RELEASE=$CXXF ${HIPDEFS:-}" "-DCMAKE_HIP_FLAGS_RELEASE=$HIPF ${HIPDEFS:-}" \
  $OPTS -DCMAKE_HIP_ARCHITECTURES=$ARCHS -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=$R \
  -Dhip_DIR=$HIPDIR -Dhipblaslt_DIR=$HLTDIR $EXTRA > $B/configure.log 2>&1 || { tail -20 $B/configure.log; fail 1 "configure failed (see $B/configure.log)"; }
LEAK=$(grep -n "core-10\.0" $B/CMakeCache.txt $B/build.ninja 2>/dev/null | head -8)
if [ -n "$LEAK" ]; then echo "$LEAK"; fail 4 "purity gate: core-10.0 still named in the $(basename $B) configuration (lines above)"; fi
echo "purity gate OK: no core-10.0 in CMakeCache.txt / build.ninja"
grep -E "^(CMAKE_PREFIX_PATH|CMAKE_HIP_COMPILER|hip_DIR|hipblaslt_DIR|ROCM_PATH)[:=]" $B/CMakeCache.txt | head
echo "build start $(date +%T)"; T0=$(date +%s)
if [ -n "${TARGET:-}" ]; then nice -n 10 $CM --build $B --target $TARGET -j$JOBS -- -k 0 > $B/build.log 2>&1; else nice -n 10 $CM --build $B -j$JOBS -- -k 0 > $B/build.log 2>&1; fi
rc=$?
echo "BUILD_RC=$rc"
grep -E "error:|^FAILED|undefined (reference|symbol)" $B/build.log | head -40 | cut -c1-260
echo "$TAG build rc=$rc duration $(( $(date +%s) - T0 )) s (end $(date +%T))"
grep -E "^FAILED" $B/build.log | sed -E "s/^FAILED: //" | cut -c1-140 | sort -u | head -40 > $RES/$TAG-failed-targets.txt; echo "failed targets: $(wc -l < $RES/$TAG-failed-targets.txt)"; cat $RES/$TAG-failed-targets.txt
[ $rc -eq 0 ] || fail 1 "build failed (build.log, failed targets above)"
if [ -n "${TARGET:-}" ]; then
  echo "target $TARGET only: strata binary not built, ldd gate on the target"
  BIN=$(find $B -maxdepth 3 -name "$TARGET" -type f | head -1)
  [ -x "$BIN" ] || fail 1 "no $TARGET binary after the build"
else
  BIN=$B/strata
  [ -x $BIN ] || fail 1 "$BIN does not exist after the build"
fi
ls -l --time-style=+%F_%T $BIN | cut -c1-120
sha256sum $BIN | tee $RES/$TAG.sha256
# runtime check: what the binary resolves with the 10.2 library path (the path comes from the shell variable, not typed)
ldd $BIN > $RES/$TAG-ldd.txt 2>&1
BAD=0
for lib in libamdhip64 libhipblaslt libhipblas libhsa-runtime64 librocblas libamd_comgr; do
  line=$(grep "$lib" $RES/$TAG-ldd.txt | head -1)
  [ -n "$line" ] || { echo "ldd: $lib not linked"; continue; }
  p=$(echo "$line" | awk '{print $3}'); rp=$(readlink -f "$p" 2>/dev/null)
  case "$rp" in "$R"/*) echo "ldd OK   $lib -> $rp";; *) echo "ldd WRONG $lib -> $rp (not under $R)"; BAD=1;; esac
done
echo "hipBLASLt files in $R/lib: $(ls $R/lib | grep -E '^libhipblaslt\.so' | tr '\n' ' ')"
echo "libamdhip64 in $R/lib: $(ls $R/lib | grep -E '^libamdhip64\.so' | tr '\n' ' ')"
echo "(for the record, build-p24 with the 10.0 path:)"
( LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib ldd $D/build-p24/strata 2>&1 | grep -E "amdhip64|hipblaslt|rocblas" | head -5 )
[ $BAD -eq 0 ] || fail 5 "the binary resolves a ROCm library outside $R with the 10.2 library path (see $RES/$TAG-ldd.txt; the system libamdhip64.so.7 of /usr/lib/x86_64-linux-gnu is a ROCm 7.1 runtime)"
echo 0 > $RES/$TAG.rc
echo "P102MAKE_DONE rc=0"
exit 0
