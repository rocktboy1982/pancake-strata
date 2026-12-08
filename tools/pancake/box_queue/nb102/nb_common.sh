# nb_common.sh - sourced by the stages nbmake-* nbtest nbtrio-* nbink-*.  POSIX sh, safe under `sh -u`.  PC-written 2026-12-05, NOT RUN on the box.
# Overrides (stub tests ONLY; the real stages never set them): NB_D (leads-test dir), NB_N (this dir), NB_FLOOR_GIB, NB_SKIP_LDD, NB_BUILD4, NB_P102.
D=${NB_D:-/home/dan/clone-of-d/pancake-box/leads-test}
N=${NB_N:-$D/nb102}   # nb102 = the 10.2 package (patched copies of the nb scripts); the old $D/nb is only read by nothing here
ROCM102=/opt/rocm/core-10.2
R=${NB_R:-$D/results}
NR=$R/nb
mkdir -p "$R" "$NR" 2>/dev/null
FLOOR=${NB_FLOOR_GIB:-25}
say() { echo "$(date '+%F %T') $*" | tee -a "$NR/${STAGE:-nb}.log"; }
finish() { echo "$1" > "$R/${RCNAME:-${STAGE:-nb}}.rc"; say "${STAGE:-nb}_DONE rc=$1"; exit "$1"; }
free_gib() { df -BG --output=avail "$1" 2>/dev/null | tail -1 | tr -dc 0-9; }
need_floor() { f=$(free_gib "$1"); [ "${f:-0}" -ge "$FLOOR" ] || { say "ERROR free space ${f:-?} GiB on $1 < floor $FLOOR GiB: refusing"; finish 3; }; }
busy() { pgrep -f "[a]btest.py|[s]erve/server.py|[q]uality_gate.py|[r]eplay_turns.py|[t]une_hipblaslt|[r]ocprof|[c]test" >/dev/null 2>&1; }
# the gate words of the waiter must not appear in a stage LINE (scripts may contain them)

# ---- 10.2 RUNTIME PROOF (nb102).  A result may only come from the 10.2 runtime.  The harness / the preset lib_dirs can silently put core-10.0 first on the library path
# (state log 2026-12-03 16:20: positives harness hard-codes LD_LIBRARY_PATH=core-10.0; 'hlscreen102 VOID').  So every engine process is sampled: /proc/PID/maps of every process whose exe is under
# $D/build-* or $D/bin (read only) -> the distinct HIP / hipBLASLt / rocBLAS / HSA / comgr shared objects it has mapped (any path).
#   rtp_start OUTFILE   start the sampler (10 s period; RTP_PERIOD overrides for stub tests)      rtp_stop   stop it, writes OUTFILE (sorted unique)
#   rtp_verdict OUTFILE  prints 'RT_PROOF ok libs=N' (every sampled library under /opt/rocm/core-10.2/) | 'RT_PROOF BAD <a library elsewhere>' | 'RT_PROOF NONE' ; returns 0 ok, 7 BAD, 0 NONE
rtp_start() { RTP_OUT=$1; : > "$RTP_OUT.raw"
  ( while :; do for p in /proc/[0-9]*; do e=$(readlink "$p/exe" 2>/dev/null); case "$e" in "$D"/build-*|"$D"/bin/*) grep -a -o '/[^ ]*lib\(amdhip64\|hipblaslt\|hipblas\|hsa-runtime64\|rocblas\|amd_comgr\)[^ /]*\.so[^ ]*' "$p/maps" 2>/dev/null >> "$RTP_OUT.raw";; esac; done; sleep "${RTP_PERIOD:-10}"; done ) &
  RTP_PID=$!; }
rtp_stop() { [ -z "${RTP_PID:-}" ] || { kill "$RTP_PID" 2>/dev/null; wait "$RTP_PID" 2>/dev/null; RTP_PID=; }; sort -u "$RTP_OUT.raw" > "$RTP_OUT" 2>/dev/null; }
rtp_verdict() {
  [ -s "$1" ] || { echo "RT_PROOF NONE (no HIP / hipBLASLt library of an engine process was sampled: read the engine logs / maps by hand)"; return 0; }
  _bad=$(grep -v '^/opt/rocm/core-10\.2/' "$1" | head -3 | tr '
' ' ')
  if [ -n "$_bad" ]; then echo "RT_PROOF BAD a runtime library outside core-10.2 is mapped: $_bad"; return 7; fi
  echo "RT_PROOF ok libs=$(grep -c . "$1") ($(grep -o 'libamdhip64[^ ]*' "$1" | head -1), $(grep -o 'libhipblaslt[^ ]*' "$1" | head -1))"; return 0
}
