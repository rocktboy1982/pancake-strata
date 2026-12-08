#!/bin/sh
# oth_make.sh VARIANT      (stages oth-mk-base oth-mk-boosts oth-mk-ctl oth-mk-mmq)   PC-written 2026-12-06 (agent a248922f), NOT RUN on the box.
# Builds llama.cpp (GGML_HIP=ON, gfx1100) against ROCm /opt/rocm/core-10.2 into a NEW isolated tree $D/others/llamacpp/.  llama.cpp is NOT our engine: nothing of nb102/rd_run is used.
#   base   : upstream ggml-org/llama.cpp at 18264f8ee545896fbca793f5ddeb48b4e53d5d4b (2026-12-02, PR #33505; the very commit of the box's Vulkan tree $D/llama-vk/src, so Vulkan rows and HIP rows share a source).  Default MMQ/hipBLAS heuristic of mmq.cu.
#   mmq    : the same tree, -DGGML_CUDA_FORCE_MMQ=ON  (kernel-level arm: MMQ everywhere, no dequant + hipBLAS fallback)
#   boosts : stew675/llama-cpp-rdna-boosts tag v18-81a22ceb7-r404 (commit 7475ea150f23c716aaa5483c979b7dccceb39848): 19 patch commits on llama.cpp 81a22ceb7, applied with the repo's own scripts/apply-all.sh (never git apply on the series)
#   ctl    : llama.cpp 81a22ceb7 WITHOUT the patches (the control of 'boosts': same base, so a boosts gain is not a base-commit gain)
# Licences (read before copying anything): llama.cpp MIT (box copy LICENSE read); rdna-boosts MIT except block 03 chunked Gated-DeltaNet kernels Apache-2.0 (third_party/radiance/ NOTICE): both allow TESTING, and MIT/Apache-2.0 allow copying with the notices.
# Guards (rc 2 refusal, rc 3 disk/busy, rc 4 purity, rc 5 ldd): free disk >= 25 GiB on $D BEFORE the build (the build needs ~2-4 GB; source ~0.2-1 GB), box not busy, no engine running.
# Results: results/oth-mk-VARIANT.rc, results/oth/oth-mk-VARIANT.log, $B/{configure,build}.log, $B/OTH_MAKE.txt.  Last lines:  OTH_USABLE variant=V bench=ok kernels=ok ldd=ok head=SHA usable=1   OTHMAKE_DONE rc=N
# ESTIMATES (not measured; the Vulkan tree built in 2 m 46 s, T-2112; HIP gfx1100-only compiles every mmq-instance-*.cu once): 10-25 min per variant with -j12.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
. "${OTH_C:-$HERE}/oth_common.sh"
V=${1:-}
case "$V" in base|mmq|boosts|ctl) ;; *) echo "usage: oth_make.sh base|mmq|boosts|ctl"; exit 2;; esac
STAGE=oth-mk-$V; RCNAME=$STAGE
PIN_A=18264f8ee545896fbca793f5ddeb48b4e53d5d4b
TAG_B=v18-81a22ceb7-r404; PIN_BOOSTS=7475ea150f23c716aaa5483c979b7dccceb39848; BASE_B=81a22ceb7
L=$O/llamacpp
need_floor "$D"
busy && { say "ERROR box busy (engine / test / tuner running): not starting"; finish 3; }   # a build needs no GPU, but its load would skew a running job
engine_running && { say "ERROR an engine is running: not building beside it"; finish 3; }
rocm102_env
mkdir -p "$L" || { say "ERROR cannot make $L"; finish 2; }
# ---- the source tree
case "$V" in
  base|mmq) SRC=$L/src-base
    if [ ! -d "$SRC/.git" ]; then
      mkdir -p "$SRC" && git -C "$SRC" init -q && git -C "$SRC" remote add origin https://github.com/ggml-org/llama.cpp \
        && git -C "$SRC" fetch -q --depth 1 origin "$PIN_A" && git -C "$SRC" checkout -q FETCH_HEAD || { say "ERROR fetch of $PIN_A failed (network?); fallback: git clone --no-hardlinks $D/llama-vk/src $SRC"; finish 2; }
    fi
    [ "$(git -C "$SRC" rev-parse HEAD)" = "$PIN_A" ] || { say "ERROR $SRC head is not $PIN_A"; finish 2; };;
  boosts|ctl) SRC=$L/src-b-$V
    if [ ! -d "$SRC/.git" ]; then
      # blobless full-history clone: the base is named by an abbreviated sha, which a shallow fetch cannot resolve
      git clone -q --filter=blob:none https://github.com/ggml-org/llama.cpp "$SRC" || { say "ERROR clone of llama.cpp failed"; finish 2; }
      git -C "$SRC" checkout -q "$BASE_B" || { say "ERROR no commit $BASE_B in llama.cpp"; finish 2; }
      if [ "$V" = boosts ]; then
        [ -d "$L/rdna-boosts/.git" ] || git clone -q https://github.com/stew675/llama-cpp-rdna-boosts "$L/rdna-boosts" || { say "ERROR clone of rdna-boosts failed"; finish 2; }
        git -C "$L/rdna-boosts" checkout -q "$TAG_B" || { say "ERROR no tag $TAG_B"; finish 2; }
        [ "$(git -C "$L/rdna-boosts" rev-parse HEAD)" = "$PIN_BOOSTS" ] || say "WARN rdna-boosts head $(git -C "$L/rdna-boosts" rev-parse HEAD) is not the pinned $PIN_BOOSTS (a re-tagged release? read release.json before trusting)"
        cp "$L/rdna-boosts/release.json" "$NR/$STAGE.release.json" 2>/dev/null
        # the repo's own applier; it creates the branch rdna-boosts (19 commits).  The script is untrusted data: it is READ by the operator first (stage oth-recon-boosts prints it); here it is run with sh, args as paths.
        git -C "$SRC" config user.email others@box.invalid; git -C "$SRC" config user.name others
        sh "$L/rdna-boosts/scripts/apply-all.sh" "$SRC" > "$NR/$STAGE.apply.log" 2>&1 || { say "ERROR apply-all.sh failed: $(tail -3 "$NR/$STAGE.apply.log" | tr '\n' ' ')"; finish 2; }
      fi
    fi;;
esac
HEAD=$(git -C "$SRC" rev-parse HEAD); git -C "$SRC" log --oneline -1 | tee "$NR/$STAGE.head.txt"
# ---- the kernel-shape patch for test-backend-ops (OURS_ONLY=1); a failure is NOT fatal (llama-bench still works), the kernels stage then refuses
KP=ok
if [ -f "$HERE/test_backend_ops_ours.patch" ] && ! grep -q OURS_ONLY "$SRC/tests/test-backend-ops.cpp"; then
  ( cd "$SRC" && patch -p1 --fuzz=3 < "$HERE/test_backend_ops_ours.patch" > "$NR/$STAGE.patch.log" 2>&1 ) || { KP=FAIL; say "WARN test-backend-ops patch failed (see $NR/$STAGE.patch.log): kernels=FAIL for this variant"; }
fi
# ---- configure + build
B=$L/build-$V-102; mkdir -p "$B"
HIPDIR=$(dirname "$(find "$ROCM102" -name hip-config.cmake 2>/dev/null | head -1)")
[ -f "$HIPDIR/hip-config.cmake" ] || { say "ERROR no hip-config.cmake under $ROCM102"; finish 2; }
EXTRA=""; [ "$V" = mmq ] && EXTRA="-DGGML_CUDA_FORCE_MMQ=ON"
say "configure start $(date +%T) variant=$V head=$HEAD"
# shellcheck disable=SC2086
$CM -S "$SRC" -B "$B" -G Ninja -DCMAKE_MAKE_PROGRAM=$NINJA_BIN -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON -DGPU_TARGETS=gfx1100 -DAMDGPU_TARGETS=gfx1100 -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DCMAKE_HIP_COMPILER=$ROCM102/lib/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=$ROCM102 -Dhip_DIR=$HIPDIR \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DGGML_CCACHE=OFF $EXTRA > "$B/configure.log" 2>&1 \
  || { tail -20 "$B/configure.log"; say "ERROR configure failed (see $B/configure.log)"; finish 1; }
LEAK=$(grep -n "core-10\.0" "$B/CMakeCache.txt" "$B/build.ninja" 2>/dev/null | head -5)
[ -z "$LEAK" ] || { echo "$LEAK"; say "ERROR purity gate: core-10.0 named in the configuration"; finish 4; }
say "purity gate OK; build start $(date +%T)"; T0=$(date +%s)
nice -n 10 $CM --build "$B" -j"${JOBS:-12}" --target llama-bench test-backend-ops -- -k 0 > "$B/build.log" 2>&1; brc=$?
say "build rc=$brc duration $(( $(date +%s) - T0 )) s"
grep -E "error:|^FAILED|undefined (reference|symbol)" "$B/build.log" | head -20 | cut -c1-240
BIN=$B/bin/llama-bench; TBO=$B/bin/test-backend-ops
[ -x "$BIN" ] || BIN=$(find "$B" -maxdepth 3 -name llama-bench -type f | head -1)
[ -x "$TBO" ] || TBO=$(find "$B" -maxdepth 3 -name test-backend-ops -type f | head -1)
BENCH=FAIL; KERN=FAIL; LDD=FAIL
[ -n "$BIN" ] && [ -x "$BIN" ] && BENCH=ok
[ "$KP" = ok ] && [ -n "$TBO" ] && [ -x "$TBO" ] && KERN=ok
if [ "$BENCH" = ok ]; then
  ldd "$BIN" > "$NR/$STAGE.ldd.txt" 2>&1; LDD=ok
  for lib in libamdhip64 libhipblas librocblas libhsa-runtime64; do
    line=$(grep "$lib" "$NR/$STAGE.ldd.txt" | head -1); [ -n "$line" ] || continue
    ldd_file=$(readlink -f "$(echo "$line" | awk '{print $3}')" 2>/dev/null)
    case "$ldd_file" in "$ROCM102"/*) echo "ldd OK   $lib -> $ldd_file";; *) echo "ldd WRONG $lib -> $ldd_file"; LDD=FAIL;; esac
  done
  sha256sum "$BIN" | tee "$NR/$STAGE.sha256"; ls -l --time-style=+%F_%T "$BIN" | cut -c1-120
fi
{ echo "variant=$V head=$HEAD tag=${TAG_B:-none} bench=$BIN tbo=$TBO"; echo "rocm=$ROCM102 hip_dir=$HIPDIR"; echo "extra=$EXTRA"; } > "$B/OTH_MAKE.txt"
f=$(free_gib "$D"); say "free disk after the build: ${f:-?} GiB (floor $FLOOR); tree+build size: $(du -sm "$L" 2>/dev/null | cut -f1) MiB"
USABLE=0; [ $brc -eq 0 ] && [ "$BENCH" = ok ] && [ "$LDD" = ok ] && USABLE=1
echo "OTH_USABLE variant=$V bench=$BENCH kernels=$KERN ldd=$LDD head=$HEAD usable=$USABLE" | tee -a "$NR/$STAGE.log"
if [ $USABLE = 1 ]; then echo "OTHMAKE_DONE rc=0"; finish 0; fi
[ "$LDD" = ok ] || finish 5
echo "OTHMAKE_DONE rc=1"; finish 1
