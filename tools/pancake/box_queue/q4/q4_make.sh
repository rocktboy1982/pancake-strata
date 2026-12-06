#!/bin/sh
# q4_make.sh (stage q4make): build upstream v0.2.27 (tag 117c554a8) at the q4_lite geometry for HIP gfx1100 against ROCm core-10.2, in OWN dirs.  PC-written 2026-12-05, NOT RUN.
# Own names only: worktree $D/q4lwt, branch nbq4l in $D/wt (a ref, no checkout there), build dir $D/build-q4l-102, results/q4make.*.  No other tree/build is touched.
# Source: the thin bundle $D/nb/pos27.bundle (ref refs/nbtmp/up27 = the v0.2.27 tag; head file $D/nb/up27.head = 117c554a849ee34b46be7055de552d32fb1aa2b1), fetched into $D/wt exactly as nb_make.sh does (git bundle verify, git fetch -f REF:refs/heads/BR, head check).
# Recipe: nb_make.sh / build4.sh options with core-10.0 -> core-10.2 (as p102_make.sh) plus -DSTRATA_GEOMETRY=q4_lite (engine/cmake/strata_geometry.cmake: THE option; default flash_next).  HIP + CUDA OFF as docs/AMD_HIP.md; STRATA_NATIVE_EXPERTS=ON as docs/QWEN4_35B.md sec.1.
#   NOT copied (stock settings): STRATA_AMD_COMMUNITY_TUNING, STRATA_WINDOW_MAX_T=16 (our recipe's two extras; Q4L_OURS=1 adds them; UNVERIFIED whether upstream's HIP package sets them).  Tests OFF: target `strata` only.
#   The 10.2 recipe has no 10.0 sibling to copy a cache from (no q4_lite 10.0 build exists), so the options are typed here; hip_DIR / hipblaslt_DIR are found under core-10.2 (p102_make.sh fallback).
#   Optional Q4L_HOST=1: ALSO build the standalone host `strata-q4-lite` (separate CMake project engine/src/q4lite: -DQ4LITE_HIP=ON -DQ4LITE_HIP_ARCH=gfx1100) into build-q4h-102; it runs only the owner's .strata tiers (Compact/Balanced/Ultra), NOT the Unsloth GGUF: default OFF.
# Guards: rc 2 inputs; rc 3 nvme floor 25 GiB (before the build) or box busy; rc 4 purity (core-10.0 string in CMakeCache/build.ninja); rc 5 ldd with LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib resolves a ROCm lib outside core-10.2; rc 1 configure/build failed or proof FAIL.
# USABLE line:  Q4MAKE_USABLE strata=ok|FAIL geometry=ok|FAIL(cache+configure.log) proof=ok|warn(qwen4exp strings N) ldd=ok|FAIL host=n/a|ok|FAIL usable=0|1 ; last line Q4MAKE_DONE rc=N.   ESTIMATE: 20-45 min (no q4_lite build was ever timed here; q20r2make 2m39s was an incremental build).
set -u
STAGE=q4make
. "${Q4_Q:-${Q4_D:-/home/dan/clone-of-d/pancake-box/leads-test}/q4}/q4_common.sh"
BND=${Q4_BND:-$D/nb/pos27.bundle}; HEADF=${Q4_HEADF:-$D/nb/up27.head}; REF=refs/nbtmp/up27; BR=nbq4l
CM=${Q4_CMAKE:-/home/linuxbrew/.linuxbrew/bin/cmake}; NINJA=${Q4_NINJA:-/home/dan/clone-of-d/src/Strata/.venv/bin/ninja}; JOBS=${Q4_JOBS:-8}
need_nvme
busy && { say "ERROR box busy (engine / test / tuner running): not starting"; finish 3; }
[ -f "$BND" ] && [ -f "$HEADF" ] || { say "ERROR no $BND or $HEADF (stage nbmake-up27's package must be in $D/nb)"; finish 2; }
[ -d "$ROCM/lib" ] || { say "ERROR no $ROCM/lib"; finish 2; }
[ -x "$CM" ] && [ -x "$NINJA" ] || { say "ERROR no cmake ($CM) or ninja ($NINJA)"; finish 2; }
cd "$D/wt" || { say "ERROR no $D/wt"; finish 2; }
git bundle verify -q "$BND" > "$QR/q4make.verify.txt" 2>&1 || { say "ERROR bundle does not verify: $(tail -3 "$QR/q4make.verify.txt" | tr '\n' ' ')"; finish 2; }
git fetch -q -f "$BND" "$REF:refs/heads/$BR" || { say "ERROR bundle fetch"; finish 2; }
[ "$(git rev-parse "$BR")" = "$(cat "$HEADF")" ] || { say "ERROR head of $BR $(git rev-parse "$BR") is not $(cat "$HEADF")"; finish 2; }
[ -d "$TREE" ] || git worktree add -q --detach "../q4lwt" "$BR" || { say "ERROR worktree add $TREE"; finish 2; }
git -C "$TREE" checkout -q -f --detach "$BR" || { say "ERROR checkout"; finish 2; }
git -C "$TREE" log --oneline -1 | tee "$R/q4make-head.txt"
[ -f "$TREE/engine/include/strata/core/geometries/q4_lite.hpp" ] && [ -f "$TREE/engine/cmake/strata_geometry.cmake" ] || { say "ERROR the tree has no q4_lite geometry (not v0.2.27?)"; finish 2; }
grep -q -a -F "STRATA_ADAPT_COST_GUARD" "$TREE/terminal/data/settings-register.json" && { say "ERROR this tree carries positives switches: not the stock tag"; finish 2; }
export PATH=$ROCM/bin:$PATH LD_LIBRARY_PATH=$ROCM/lib ROCM_PATH=$ROCM HIP_PATH=$ROCM HIP_VISIBLE_DEVICES=0
HIPDIR=$(dirname "$(find "$ROCM" -name hip-config.cmake 2>/dev/null | head -1)")
HLTDIR=$(dirname "$(find "$ROCM" -name hipblaslt-config.cmake 2>/dev/null | head -1)")
[ -f "$HIPDIR/hip-config.cmake" ] && [ -f "$HLTDIR/hipblaslt-config.cmake" ] || { say "ERROR no hip-config.cmake / hipblaslt-config.cmake under $ROCM"; finish 2; }
OURS=""; [ "${Q4L_OURS:-0}" = 1 ] && OURS="-DSTRATA_AMD_COMMUNITY_TUNING=ON -DSTRATA_WINDOW_MAX_T=16"
mkdir -p "$BDIR"
say "configure start $(date +%T) hip_DIR=$HIPDIR hipblaslt_DIR=$HLTDIR ours=${Q4L_OURS:-0}"
# shellcheck disable=SC2086
$CM -S "$TREE/engine" -B "$BDIR" -G Ninja -DCMAKE_MAKE_PROGRAM="$NINJA" -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG" "-DCMAKE_HIP_FLAGS_RELEASE=-O3 -DNDEBUG" \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF $OURS \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER="$ROCM/lib/llvm/bin/clang++" -DCMAKE_PREFIX_PATH="$ROCM" -Dhip_DIR="$HIPDIR" -Dhipblaslt_DIR="$HLTDIR" > "$BDIR/configure.log" 2>&1 \
  || { tail -20 "$BDIR/configure.log"; say "ERROR configure failed (see $BDIR/configure.log)"; finish 1; }
LEAK=$(grep -n "core-10\.0" "$BDIR/CMakeCache.txt" "$BDIR/build.ninja" 2>/dev/null | head -8)
[ -z "$LEAK" ] || { echo "$LEAK"; say "ERROR purity gate: core-10.0 named in the configuration"; finish 4; }
say "purity gate OK (no core-10.0 in CMakeCache.txt / build.ninja)"
GEO=FAIL
grep -q "^STRATA_GEOMETRY:STRING=q4_lite" "$BDIR/CMakeCache.txt" && grep -q "strata: compiled geometry q4_lite" "$BDIR/configure.log" && GEO=ok
say "geometry check: $GEO ($(grep 'compiled geometry' "$BDIR/configure.log" | head -1))"
say "build start $(date +%T)"; T0=$(date +%s)
nice -n 10 $CM --build "$BDIR" --target strata -j"$JOBS" > "$BDIR/build.log" 2>&1; brc=$?
say "build rc=$brc duration $(( $(date +%s) - T0 )) s"
grep -E "^FAILED" "$BDIR/build.log" 2>/dev/null | sed -E "s/^FAILED: //" | cut -c1-140 | sort -u | head -40 > "$R/q4make-failed-targets.txt"
grep -E "error:|undefined (reference|symbol)" "$BDIR/build.log" | head -20 | cut -c1-240
STR=FAIL; [ "$brc" = 0 ] && [ -x "$EXE" ] && STR=ok
PRF=FAIL; LDD=ok
if [ $STR = ok ]; then
  sha256sum "$EXE" | tee "$R/q4make.sha256"; ls -l --time-style=+%F_%T "$EXE" | cut -c1-120
  n=$(grep -a -c "qwen4exp" "$EXE"); if [ "${n:-0}" -gt 0 ]; then PRF=ok; else PRF="warn(qwen4exp strings 0: the string is an expectation, UNVERIFIED)"; fi
  ldd "$EXE" > "$R/q4make-ldd.txt" 2>&1     # LD_LIBRARY_PATH=$ROCM/lib is exported above = /opt/rocm/core-10.2/lib
  for lib in libamdhip64 libhipblaslt libhipblas libhsa-runtime64 librocblas libamd_comgr; do
    line=$(grep "$lib" "$R/q4make-ldd.txt" | head -1); [ -n "$line" ] || continue
    rp=$(readlink -f "$(echo "$line" | awk '{print $3}')" 2>/dev/null)
    case "$rp" in "$ROCM"/*) echo "ldd OK $lib -> $rp";; *) echo "ldd WRONG $lib -> $rp (not under $ROCM)"; LDD=FAIL;; esac
  done
fi
HOST=n/a
if [ "${Q4L_HOST:-0}" = 1 ] && [ $STR = ok ]; then
  HB=$D/build-q4h-102; mkdir -p "$HB"
  $CM -S "$TREE/engine/src/q4lite" -B "$HB" -G Ninja -DCMAKE_MAKE_PROGRAM="$NINJA" -DCMAKE_BUILD_TYPE=Release -DQ4LITE_HIP=ON -DQ4LITE_HIP_ARCH=gfx1100 \
    -DCMAKE_HIP_COMPILER="$ROCM/lib/llvm/bin/clang++" -DCMAKE_PREFIX_PATH="$ROCM" > "$HB/configure.log" 2>&1 && nice -n 10 $CM --build "$HB" -j"$JOBS" > "$HB/build.log" 2>&1
  if [ -x "$HB/strata-q4-lite" ]; then HOST=ok; sha256sum "$HB/strata-q4-lite" | tee "$R/q4make-host.sha256"; else HOST=FAIL; fi
fi
USABLE=0; [ $STR = ok ] && [ $GEO = ok ] && [ $LDD = ok ] && case "$PRF" in FAIL) :;; *) USABLE=1;; esac
[ "$HOST" = FAIL ] && USABLE=0
echo "Q4MAKE_USABLE strata=$STR geometry=$GEO proof=$PRF ldd=$LDD host=$HOST usable=$USABLE" | tee -a "$QR/q4make.log"
say "free disk after the build: $(free_gib "$NVME") GiB (floor $NVME_FLOOR)"
[ "$LDD" = FAIL ] && finish 5
[ $USABLE = 1 ] && finish 0
finish 1
