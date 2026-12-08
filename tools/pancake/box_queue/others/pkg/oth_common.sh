#!/bin/sh
# oth_common.sh - sourced by the stages oth-* of the "others' MMQ / prompt GEMM" package.  POSIX sh, safe under `sh -u`.
# PC-written 2026-12-06 (agent a248922f), NOT RUN on the box.  Pattern of nb102/nb_common.sh (floor, busy, say, finish, rtp_*), but for programs that are NOT our engine:
#   * every program lives under $O = $D/others/<name>/ (a NEW isolated tree; nothing inside an existing tree is written)
#   * the ROCm 10.2 proof is a /proc/PID/maps sampler over exe paths under $O (nb_common.sh's sampler only looks under $D/build-* and $D/bin)
#   * a MINI WATCHDOG (oth_watch_*) replaces nb102/rd_watch.py: rd_watch.py reads engine logs ('engine started', 'hipBLASLt tuning enabled ... 100500') and cannot judge llama-bench.
#     It samples the maps of the exact child pid every 5 s; a core-10.0 (or any non-core-10.2) HIP library = kill THAT pid only (never pkill -f), rc 7.
# Overrides for stub tests ONLY: OTH_D OTH_FLOOR_GIB OTH_NOGPU=1 OTH_PERIOD.
D=${OTH_D:-/home/dan/clone-of-d/pancake-box/leads-test}
O=$D/others
ROCM102=/opt/rocm/core-10.2
R=$D/results
NR=$R/oth
mkdir -p "$R" "$NR" 2>/dev/null
FLOOR=${OTH_FLOOR_GIB:-25}
CM=/home/linuxbrew/.linuxbrew/bin/cmake
NINJA_BIN=/home/dan/clone-of-d/src/Strata/.venv/bin/ninja
say() { echo "$(date '+%F %T') $*" | tee -a "$NR/${STAGE:-oth}.log"; }
finish() { echo "$1" > "$R/${RCNAME:-${STAGE:-oth}}.rc"; say "${STAGE:-oth}_DONE rc=$1"; exit "$1"; }
free_gib() { df -BG --output=avail "$1" 2>/dev/null | tail -1 | tr -dc 0-9; }
need_floor() { f=$(free_gib "$1"); [ "${f:-0}" -ge "$FLOOR" ] || { say "ERROR free space ${f:-?} GiB on $1 < floor $FLOOR GiB: refusing"; finish 3; }; }

# one GPU job at a time: no engine / test / tuner / profiler / other oth-* program running (same busy set as nb_common.sh plus our own binaries)
busy() { pgrep -f "[a]btest.py|[s]erve/server.py|[q]uality_gate.py|[r]eplay_turns.py|[t]une_hipblaslt|[r]ocprof|[c]test|[l]lama-bench|[t]est-backend-ops|[i]nt8_ceiling" >/dev/null 2>&1; }
# an engine holds 33-42 GB of VRAM+RAM: any process whose exe is under $D/build-* or $D/bin means the box is not ours to use
engine_running() {
  for p in /proc/[0-9]*; do e=$(readlink "$p/exe" 2>/dev/null); case "$e" in "$D"/build-*|"$D"/bin/*) return 0;; esac; done; return 1; }
# VRAM used on the largest card (bytes) from sysfs; the desktop may hold a few hundred MiB
vram_used_mib() {
  m=0; for f in /sys/class/drm/card[0-9]*/device/mem_info_vram_used; do [ -r "$f" ] || continue; v=$(cat "$f" 2>/dev/null); v=$((v / 1048576)); [ "$v" -gt "$m" ] && m=$v; done; echo "$m"; }
gpu_must_be_idle() {
  [ "${OTH_NOGPU:-0}" = 1 ] && return 0
  busy && { say "ERROR box busy (engine / test / tuner / another oth program running): not starting"; finish 3; }
  engine_running && { say "ERROR an engine binary under $D/build-* or $D/bin is running: not starting"; finish 3; }
  vu=$(vram_used_mib); [ "$vu" -le 1536 ] || { say "ERROR VRAM used $vu MiB > 1536: a GPU job holds memory: not starting"; finish 3; }
  say "gpu idle check ok: busy=no engine=no vram_used_mib=$vu"; }

# ---- the ROCm 10.2 runtime for this shell and every child (ROCm 10.2 ships libamdhip64.so.7.17; /usr/lib/x86_64-linux-gnu has a ROCm 7.1 libamdhip64.so.7: it must never win)
rocm102_env() {
  [ -d "$ROCM102/lib" ] || { say "ERROR no $ROCM102/lib"; finish 2; }
  export PATH=$ROCM102/bin:$PATH LD_LIBRARY_PATH=$ROCM102/lib ROCM_PATH=$ROCM102 HIP_PATH=$ROCM102 HIP_VISIBLE_DEVICES=0; }

# ---- runtime proof: sample /proc/PID/maps of every process whose exe is under $O, list the HIP / hipBLAS / rocBLAS / HSA / comgr objects mapped
#   oth_rtp_start OUTFILE | oth_rtp_stop | oth_rtp_verdict OUTFILE  -> 'OTH_RT_PROOF ok libs=N (libamdhip64...)' | 'OTH_RT_PROOF BAD ...' (rc 7) | 'OTH_RT_PROOF NONE'
oth_rtp_start() { RTP_OUT=$1; : > "$RTP_OUT.raw"
  ( while :; do for p in /proc/[0-9]*; do e=$(readlink "$p/exe" 2>/dev/null); case "$e" in "$O"/*) grep -a -o '/[^ ]*lib\(amdhip64\|hipblaslt\|hipblas\|hsa-runtime64\|rocblas\|amd_comgr\)[^ /]*\.so[^ ]*' "$p/maps" 2>/dev/null >> "$RTP_OUT.raw";; esac; done; sleep "${OTH_PERIOD:-5}"; done ) &
  RTP_PID=$!; }
oth_rtp_stop() { [ -z "${RTP_PID:-}" ] || { kill "$RTP_PID" 2>/dev/null; wait "$RTP_PID" 2>/dev/null; RTP_PID=; }; sort -u "$RTP_OUT.raw" > "$RTP_OUT" 2>/dev/null; }
oth_rtp_verdict() {
  [ -s "$1" ] || { echo "OTH_RT_PROOF NONE (no HIP library of a program under $O was sampled: read the maps by hand)"; return 0; }
  _bad=$(grep -v '^/opt/rocm/core-10\.2/' "$1" | head -3 | tr '\n' ' ')
  if [ -n "$_bad" ]; then echo "OTH_RT_PROOF BAD a runtime library outside core-10.2 is mapped: $_bad"; return 7; fi
  echo "OTH_RT_PROOF ok libs=$(grep -c . "$1") ($(grep -o 'libamdhip64[^ ]*' "$1" | head -1), $(grep -o 'libhipblaslt[^ ]*' "$1" | head -1))"; return 0; }

# ---- mini watchdog: oth_watch_start PID MARKER ; kills exactly PID (and nothing else) on the first non-10.2 library
oth_watch_start() { WPID_TARGET=$1; WMARK=$2; rm -f "$WMARK"
  ( while kill -0 "$WPID_TARGET" 2>/dev/null; do
      bad=$(grep -a -o '/[^ ]*lib\(amdhip64\|hipblaslt\|hipblas\|hsa-runtime64\|rocblas\|amd_comgr\)[^ /]*\.so[^ ]*' "/proc/$WPID_TARGET/maps" 2>/dev/null | sort -u | grep -v '^/opt/rocm/core-10\.2/' | head -2 | tr '\n' ' ')
      if [ -n "$bad" ]; then echo "OTH_WATCH_FIRED pid=$WPID_TARGET non-10.2 library: $bad" > "$WMARK"; kill "$WPID_TARGET" 2>/dev/null; break; fi
      sleep "${OTH_PERIOD:-5}"; done ) &
  WWATCH=$!; }
oth_watch_stop() { [ -z "${WWATCH:-}" ] || { kill "$WWATCH" 2>/dev/null; wait "$WWATCH" 2>/dev/null; WWATCH=; }; }
