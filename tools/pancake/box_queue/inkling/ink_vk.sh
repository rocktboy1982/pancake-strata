#!/bin/sh
# ink_vk.sh (stage inkvk): llama.cpp VULKAN reference, part 1: (1) Vulkan driver / toolchain check (reports, installs NOTHING), (2) build llama-bench + llama-server (Vulkan backend,
# Release, Makefiles, -j8, nice) into the NEW folder $D/llama-vk/ from llama.cpp tag b12948 (commit 18264f8ee545896fbca793f5ddeb48b4e53d5d4b, 2026-12-03; its src/llama-arch.cpp has
# inkling2_loop AND qwen4exp, checked on the PC with gh). Disk: shallow clone ~0.3 GB + build ~1 GB (budget < 3 GB; the stage stops if free disk < 30 GB).
# Missing prerequisite = a clear report line and rc 2 (never a silent fail): package names are in the line. Last line: INKVK_DONE rc=N.   Box job, NOT RUN (PC session 2026-12-03).
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/ink_common.sh
TAG=b12948; SHA=18264f8ee545896fbca793f5ddeb48b4e53d5d4b
V=$D/llama-vk; CM=/home/linuxbrew/.linuxbrew/bin/cmake
finish() { echo "INKVK_DONE rc=$1"; echo "$1" > "$RES/inkvk.rc"; exit "$1"; }
miss=0
say "== Vulkan driver"
ls /usr/share/vulkan/icd.d/ 2>&1 | tr '\n' ' '; echo
[ -f /usr/share/vulkan/icd.d/radeon_icd.json ] || { say "MISSING: RADV ICD (package mesa-vulkan-drivers)"; miss=1; }
if command -v vulkaninfo >/dev/null 2>&1; then
  timeout -k 5 60 vulkaninfo --summary > "$RES/vulkaninfo.txt" 2>&1; grep -E "deviceName|driverName|driverInfo|apiVersion|deviceType" "$RES/vulkaninfo.txt" | head -16
  grep -qi "7900" "$RES/vulkaninfo.txt" || { say "MISSING: no RX 7900 in vulkaninfo (check the RADV driver and /dev/dri access of this user)"; miss=1; }
else say "MISSING: vulkaninfo (package vulkan-tools)"; miss=1; fi
say "== build prerequisites"
command -v glslc >/dev/null 2>&1 && say "glslc: $(command -v glslc) $(glslc --version 2>&1 | head -1)" || { say "MISSING: glslc (package glslc or shaderc)"; miss=1; }
[ -f /usr/include/vulkan/vulkan.h ] && say "vulkan headers: ok" || { say "MISSING: /usr/include/vulkan/vulkan.h (package libvulkan-dev)"; miss=1; }
[ -f /usr/include/spirv/unified1/spirv.hpp ] || [ -f /usr/include/spirv-headers/spirv.hpp ] || say "note: spirv-headers not found (package spirv-headers); the build may still fetch what it needs"
for t in git g++ make; do command -v $t >/dev/null 2>&1 || { say "MISSING: $t"; miss=1; }; done
[ -x "$CM" ] || { say "MISSING: cmake at $CM"; miss=1; }
[ $miss -eq 0 ] || { say "INKVK: prerequisites missing: nothing built (the owner has sudo: install the packages named above)"; finish 2; }
f=$(free_bytes "$D"); [ "$f" -gt 33000000000 ] || { say "STOP: free disk $((f / 1000000000)) GB (floor 30 GB + 3 GB budget)"; finish 3; }
mkdir -p "$V"
if [ ! -d "$V/src/.git" ]; then
  say "== clone llama.cpp $TAG (shallow)"
  git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp "$V/src" || { say "clone failed (network?)"; rm -rf "$V/src"; finish 4; }
fi
got=$(git -C "$V/src" rev-parse HEAD); say "source commit $got"
[ "$got" = "$SHA" ] || { say "STOP: commit differs from the pin $SHA"; finish 4; }
grep -c -E "inkling2_loop|qwen4exp" "$V/src/src/llama-arch.cpp" | sed 's/^/arch lines for inkling2_loop|qwen4exp: /'
if [ -x "$V/build/bin/llama-bench" ] && [ -x "$V/build/bin/llama-server" ]; then say "binaries present: no build"; else
  say "== configure + build (Vulkan, Release; llama-bench and llama-server only)"
  T0=$(date +%s)
  "$CM" -S "$V/src" -B "$V/build" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF > "$V/configure.log" 2>&1 || { tail -25 "$V/configure.log"; say "configure failed"; finish 5; }
  grep -i -E "vulkan" "$V/configure.log" | head -6
  timeout -k 120 5400 nice -n 10 "$CM" --build "$V/build" -j8 --target llama-bench llama-server > "$V/build.log" 2>&1
  rc=$?; say "build rc=$rc in $(( $(date +%s) - T0 )) s"
  grep -E "error:|Error " "$V/build.log" | head -20 | cut -c1-240
  [ $rc -eq 0 ] && [ -x "$V/build/bin/llama-bench" ] || finish 6
fi
timeout -k 5 60 "$V/build/bin/llama-bench" --help > "$RES/llama-bench-help.txt" 2>&1; grep -E "n-depth|n-cpu-moe|flash-attn|cache-type" "$RES/llama-bench-help.txt" | head
timeout -k 5 60 "$V/build/bin/llama-bench" --list-devices 2>&1 | head -6
du -sh "$V" | tail -1
finish 0
