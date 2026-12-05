#!/bin/sh
# q4d_make.sh VARIANT (stages q4dmkfp8 / q4dmkopt): a second build of the v0.2.27 q4_lite HIP engine with ONE compile-time difference.  PC-written 2026-12-05, NOT RUN.  CPU only (no GPU).
#   fp8  build-q4l-nofp8-102: engine/cmake/strata_geometry.cmake without add_compile_definitions(STRATA_KV_FP8=1) (issue 8089: that define is said to cost ~25% of the HIP decode; --kv int8 never runs the fp8 branches).
#   opt  build-q4l-opt-102:   the STRATA_Q4_OPT=1 define also for HIP (upstream fences it to CUDA: "a HIP q4_lite build ... compile[s] the text they had").  EXPECTED TO FAIL to compile or link: the failing
#        translation units / symbols are the port work list of the Q4_OPT HIP port (DEEP-DIVE section E).  A failed opt build is a RESULT (rc 0, $QR/q4dmkopt.result = fail), not an error.
# The source tree is a hard-link copy of the q4make worktree ($TREE = q4lwt, v0.2.27): no git command is run; the one edited file gets a fresh inode first (the original stays untouched: checked).
# Recipe = q4_make.sh (ROCm 10.2 only, purity gate, geometry gate).  Build time of the stock build was 121 s (MEASURED, q4make.log).
# rc: 0 | 1 build failed (fp8 only) | 2 inputs | 3 floors / busy | 4 edit or purity gate | 5 ldd.  Last line Q4DMK_DONE.
set -u
VAR=${1:-}
case "$VAR" in fp8|opt) ;; *) echo "usage: q4d_make.sh fp8|opt"; exit 2;; esac
STAGE=q4dmk$VAR
. "${Q4D_Q:-${Q4D_D:-/home/dan/clone-of-d/pancake-box/leads-test}/q4d}/q4d_common.sh"
CM=${Q4_CMAKE:-/home/linuxbrew/.linuxbrew/bin/cmake}; NINJA=${Q4_NINJA:-/home/dan/clone-of-d/src/Strata/.venv/bin/ninja}; JOBS=${Q4_JOBS:-8}
need_nvme
busy && { say "ERROR box busy"; finish 3; }
need_rc q4make
[ -d "$TREE/engine" ] || { say "ERROR no $TREE (stage q4make)"; finish 2; }
[ -x "$CM" ] && [ -x "$NINJA" ] || { say "ERROR no cmake / ninja"; finish 2; }
VT=$D/q4dwt-$VAR
if [ "$VAR" = fp8 ]; then VBD=$D/build-q4l-nofp8-102; else VBD=$Q4D_OPT_BDIR; fi
GEOF=engine/cmake/strata_geometry.cmake
[ -d "$VT" ] || cp -al "$TREE" "$VT" || { say "ERROR cp -al $TREE $VT"; finish 2; }
rm -f "$VT/.git"
rm -f "$VT/$GEOF"; cp -p "$TREE/$GEOF" "$VT/$GEOF" || { say "ERROR copy of $GEOF"; finish 2; }     # a fresh inode: sed -i below must never touch the original
if [ "$VAR" = fp8 ]; then
  sed -i '/add_compile_definitions(STRATA_KV_FP8=1)/d' "$VT/$GEOF"
  [ "$(grep -c 'STRATA_KV_FP8=1' "$VT/$GEOF")" = 0 ] && [ "$(grep -c 'STRATA_KV_FP8=1' "$TREE/$GEOF")" -ge 1 ] || { say "ERROR the edit: the copy still has the define or the original lost it"; finish 4; }
else
  sed -i 's/ AND STRATA_ENABLE_CUDA AND NOT STRATA_ENABLE_HIP)/)/' "$VT/$GEOF"
  # the `if(...)` line right above add_compile_definitions(STRATA_Q4_OPT=1) must have lost the HIP fence in the copy and still carry it in the original
  grep -B1 'add_compile_definitions(STRATA_Q4_OPT=1)' "$TREE/$GEOF" | head -1 | grep -q 'NOT STRATA_ENABLE_HIP' && ! grep -B1 'add_compile_definitions(STRATA_Q4_OPT=1)' "$VT/$GEOF" | head -1 | grep -q 'STRATA_ENABLE_HIP'     || { say "ERROR the edit of the Q4_OPT condition did not apply (text moved?)"; finish 4; }
fi
diff "$TREE/$GEOF" "$VT/$GEOF" > "$QR/q4dmk$VAR.edit.diff"; say "edit: $(grep -c '^[<>]' "$QR/q4dmk$VAR.edit.diff") changed lines (diff in $QR/q4dmk$VAR.edit.diff)"
export PATH=$ROCM/bin:$PATH LD_LIBRARY_PATH=$ROCM/lib ROCM_PATH=$ROCM HIP_PATH=$ROCM HIP_VISIBLE_DEVICES=0
HIPDIR=$(dirname "$(find "$ROCM" -name hip-config.cmake 2>/dev/null | head -1)")
HLTDIR=$(dirname "$(find "$ROCM" -name hipblaslt-config.cmake 2>/dev/null | head -1)")
[ -f "$HIPDIR/hip-config.cmake" ] && [ -f "$HLTDIR/hipblaslt-config.cmake" ] || { say "ERROR no hip / hipblaslt cmake config under $ROCM"; finish 2; }
mkdir -p "$VBD"
say "configure start $(date +%T) tree=$VT build=$VBD"
# shellcheck disable=SC2086
$CM -S "$VT/engine" -B "$VBD" -G Ninja -DCMAKE_MAKE_PROGRAM="$NINJA" -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG" "-DCMAKE_HIP_FLAGS_RELEASE=-O3 -DNDEBUG" \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER="$ROCM/lib/llvm/bin/clang++" -DCMAKE_PREFIX_PATH="$ROCM" -Dhip_DIR="$HIPDIR" -Dhipblaslt_DIR="$HLTDIR" > "$VBD/configure.log" 2>&1 \
  || { tail -20 "$VBD/configure.log"; say "ERROR configure failed (see $VBD/configure.log)"; finish 1; }
LEAK=$(grep -n "core-10\.0" "$VBD/CMakeCache.txt" "$VBD/build.ninja" 2>/dev/null | head -8)
[ -z "$LEAK" ] || { echo "$LEAK"; say "ERROR purity gate: core-10.0 named in the configuration"; finish 4; }
grep -q "^STRATA_GEOMETRY:STRING=q4_lite" "$VBD/CMakeCache.txt" && grep -q "strata: compiled geometry q4_lite" "$VBD/configure.log" || { say "ERROR geometry gate"; finish 4; }
NF=$(grep -c "STRATA_KV_FP8" "$VBD/build.ninja"); NO=$(grep -c "STRATA_Q4_OPT" "$VBD/build.ninja")
say "compile-definition census in build.ninja: STRATA_KV_FP8 lines=$NF  STRATA_Q4_OPT lines=$NO  (fp8 build needs 0 / 0; opt build needs >= 1 for Q4_OPT)"
if [ "$VAR" = fp8 ] && [ "$NF" != 0 ]; then say "ERROR the fp8 define is still in build.ninja"; finish 4; fi
if [ "$VAR" = opt ] && [ "$NO" = 0 ]; then say "ERROR the Q4_OPT define did not reach build.ninja"; finish 4; fi
say "build start $(date +%T)"; T0=$(date +%s)
nice -n 10 $CM --build "$VBD" --target strata -j"$JOBS" > "$VBD/build.log" 2>&1; brc=$?
say "build rc=$brc duration $(( $(date +%s) - T0 )) s"
grep -E "^FAILED" "$VBD/build.log" 2>/dev/null | sed -E "s/^FAILED: //" | cut -c1-160 | sort -u | head -60 > "$QR/q4dmk$VAR.failed.txt"
grep -E "error:|undefined (reference|symbol)" "$VBD/build.log" 2>/dev/null | cut -c1-260 | sort -u | head -80 > "$QR/q4dmk$VAR.errors.txt"
say "failed targets: $(wc -l < "$QR/q4dmk$VAR.failed.txt"), distinct error lines: $(wc -l < "$QR/q4dmk$VAR.errors.txt") (files in $QR)"
if [ "$brc" = 0 ] && [ -x "$VBD/strata" ]; then
  sha256sum "$VBD/strata" | tee "$QR/q4dmk$VAR.sha256"
  ldd "$VBD/strata" > "$QR/q4dmk$VAR.ldd.txt" 2>&1
  for lib in libamdhip64 libhipblaslt libhipblas libhsa-runtime64 librocblas libamd_comgr; do
    line=$(grep "$lib" "$QR/q4dmk$VAR.ldd.txt" | head -1); [ -n "$line" ] || continue
    rp=$(readlink -f "$(echo "$line" | awk '{print $3}')" 2>/dev/null)
    case "$rp" in "$ROCM"/*) :;; *) say "ERROR ldd $lib -> $rp (not under $ROCM)"; finish 5;; esac
  done
  echo ok > "$QR/q4dmk$VAR.result"; say "Q4DMK_RESULT $VAR build=ok"; finish 0
fi
echo fail > "$QR/q4dmk$VAR.result"; say "Q4DMK_RESULT $VAR build=FAIL"
if [ "$VAR" = opt ]; then say "the opt build failed as expected: read $QR/q4dmkopt.errors.txt (the port work list)"; finish 0; fi
finish 1
