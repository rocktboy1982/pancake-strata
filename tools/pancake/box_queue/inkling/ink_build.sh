#!/bin/sh
# ink_build.sh (stage inkbuild): builds the standalone Inkling engine target ONLY IF its binary is missing (INK_BUILD_FORCE=1: run the target anyway; ninja then only
# relinks / rebuilds what changed). Reuses the configured HIP gfx1100 build dir build-p24 (Release, Ninja, STRATA_BUILD_INKLING=ON, ROCm 10.0: read from its CMakeCache on 2026-12-03);
# the target is "strata-inkling" (engine/src/inkling2/CMakeLists.txt add_executable), output build-p24/src/inkling2/strata-inkling. Only that target: disk growth = a few object files + the link.
# On 2026-12-03 the binary was already there (8,328,576 bytes, Dec 2 17:42): this stage is then a no-op that records version, sha256, ldd and the source commit.
# Last line: INKBUILD_DONE rc=N.   Box job, NOT RUN (PC session 2026-12-03).
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/ink_common.sh
CM=/home/linuxbrew/.linuxbrew/bin/cmake
finish() { echo "INKBUILD_DONE rc=$1"; echo "$1" > "$RES/inkbuild.rc"; exit "$1"; }
say "source tree: $(git -C "$WT" log --oneline -1 2>&1 | cut -c1-120)"
[ -f "$D/build-p24/build.ninja" ] || { say "ERROR: $D/build-p24 is not a configured build dir"; finish 2; }
grep -E '^(STRATA_BUILD_INKLING|STRATA_ENABLE_HIP|CMAKE_HIP_ARCHITECTURES|CMAKE_BUILD_TYPE)' "$D/build-p24/CMakeCache.txt"
f=$(free_bytes "$D"); [ "$f" -gt 31000000000 ] || { say "ERROR: free disk $((f / 1000000000)) GB: under the 30 GB floor plus margin"; finish 3; }
if [ -x "$BIN" ] && [ "${INK_BUILD_FORCE:-0}" != "1" ]; then
  say "binary present: $(ls -l --time-style=+%F_%T "$BIN" | cut -c1-120): no build"
else
  say "building target strata-inkling in build-p24 (ROCm $INK_ROCM)"
  T0=$(date +%s)
  nice -n 10 "$CM" --build "$D/build-p24" -j8 --target strata-inkling > "$RES/inkbuild.build.out" 2>&1
  rc=$?
  say "build rc=$rc in $(( $(date +%s) - T0 )) s"
  grep -E "error:|^FAILED|undefined (reference|symbol)" "$RES/inkbuild.build.out" | head -30 | cut -c1-240
  tail -3 "$RES/inkbuild.build.out"
  [ $rc -eq 0 ] || finish 7
fi
[ -x "$BIN" ] || { say "ERROR: $BIN missing after the build"; finish 7; }
sha256sum "$BIN" | tee "$RES/ink_bin.sha256"
timeout -k 10 60 "$BIN" --version 2>&1 | head -3
say "libraries the binary needs from ROCm / HIP, and anything missing:"
ldd "$BIN" 2>&1 | grep -E "hip|rocm|amdhip|hsa|not found" | head -20
say "does the binary carry the HIP backend (device line is printed by --selfcheck in stage inkcheck)"
finish 0
