#!/bin/sh
# LEADS.md Part X X22 (tka3220 5fe026bf88, MI100-tuned GEMV family), step 1: a gfx1100 micro-bench of the dense IQ3_S / IQ2_XS decode GEMVs and of the IQ2_XS expert
# gate/up kernels, with bitwise parity between the in-tree variants.  No engine change, no engine start, no model.  NEW file; never edits or kills anything, never
# deletes a file.  IDLE ONLY: refuses (exit 3) while a busy-pattern process runs, does not wait.
#   sh tools/pancake/box_chains/x22-gemv-microbench.v1.sh [SRC_TREE] [BUILD_DIR]
#   SRC_TREE default /home/dan/clone-of-d/src/Strata-win (synced with tar xmf from branch port/v0223-leads-coder, mtimes reset)
#   BUILD_DIR default /home/dan/clone-of-d/src/build-win (the normal build; the bench targets are new, the script builds only them)
# Steps:  A  build gemv_variant_bench and expdec_bench (cmake --build, the only build this script starts)
#         B  gemv_variant_bench 500 (device 0), three runs, output files only: per shape, ncols 1/2/4/8, variants default / rdna_wave3 / old_iq: us, GB/s, pct of peak,
#            bitwise parity with default and with single-column calls; the final "room" lines say which case runs under 50 percent of peak at ncols 1
#         C  expdec_bench 300 -1 20 17/20,17/42 def,dec: the IQ2_XS expert gate/up rows (the lead's 403 -> 157 us case) default against EXPDEC, bitwise
# Decision (LEADS.md X22): a case at or above 80 percent of peak in every variant has no room: record it and stop.  A case under 50 percent is where the fork's
# kernels (MMVX*, GX2, DOWN_L10 / L20) could pay: port them as a candidate (-DSTRATA_X22_CANDIDATE, see the header of src/kernels/gemv_variant_bench.cpp) and time them
# with this script; the full MI100 port only follows a measured win.  Record every number in TEST_LEDGER.md rows only.
# Output: /home/dan/auto-runs/x22-microbench-<timestamp>/ (chain.log, bench-*.txt, expdec.txt).  Ends with the line X22_MICROBENCH_DONE.
SRC=${1:-/home/dan/clone-of-d/src/Strata-win}
BLD=${2:-/home/dan/clone-of-d/src/build-win}
TS=$(date +%Y%m%d_%H%M%S)
OUT=/home/dan/auto-runs/x22-microbench-$TS
CM=${CM:-/home/linuxbrew/.linuxbrew/bin/cmake}
. "$(dirname "$0")/../rocm_root.sh"   # STRATA_ROCM_ROOT, else the highest /opt/rocm/core-X.Y; one line + exit 3 when unusable
export LD_LIBRARY_PATH=$STRATA_ROCM_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0}
busy() { pgrep -f "[c]make --build|[n]inja|[c]lang|[c]c1plus|[c]test|[a]btest.py|[t]ask_gate.py|[r]eplay_turns.py|[q]uality_gate.py|[n]ight_queue.py|[s]erve/server.py|[s]trata --serve|[b]ench-sweep|[b]ench-sched|[r]un-queue-us|[w]in-chain[A-Za-z0-9]*\.sh|[g]emv_variant_bench|[e]xpdec_bench|[b]6_mmvq_bench" >/dev/null; }
if busy; then
  echo "REFUSED $(date +%F_%T): a busy-pattern process is running; the micro-bench needs an idle box. Nothing was done." >&2
  exit 3
fi
mkdir -p "$OUT" || exit 2
L=$OUT/chain.log
say() { echo "$(date +%T) $*" >> "$L"; echo "$*"; }
freekb() { df -Pk "$1" | awk 'NR==2{print $4}'; }
say "START x22-gemv-microbench.v1 src=$SRC build=$BLD out=$OUT"
[ -f "$SRC/engine/src/kernels/gemv_variant_bench.cpp" ] || [ -f "$SRC/src/kernels/gemv_variant_bench.cpp" ] || { say "FATAL the tree $SRC has no gemv_variant_bench.cpp: sync port/v0223-leads-coder first (tar xmf, mtimes reset)"; exit 2; }
[ "$(freekb /)" -gt 2097152 ] || { say "SKIPPED: / has less than 2 GB free ($(freekb /) KB); nothing deleted"; exit 2; }
say "A: build gemv_variant_bench expdec_bench in $BLD"
nice -n 10 "$CM" --build "$BLD" -j8 --target gemv_variant_bench expdec_bench >> "$L" 2>&1; rc=$?; say "A exit=$rc"
[ "$rc" -eq 0 ] || { say "ERROR: the build failed; see chain.log"; say "END x22-gemv-microbench.v1 (X22_MICROBENCH_DONE)"; exit 1; }
GB=$(find "$BLD" -name gemv_variant_bench -type f 2>/dev/null | head -1)
EB=$(find "$BLD" -name expdec_bench -type f 2>/dev/null | head -1)
if [ -x "$GB" ] && ! busy; then
  for i in 1 2 3; do
    "$GB" 500 0 all > "$OUT/bench-$i.txt" 2>&1; say "B run $i exit=$? (bench-$i.txt)"
  done
else say "B skipped (no gemv_variant_bench binary or the box became busy)"; fi
if [ -x "$EB" ] && ! busy; then
  "$EB" 300 -1 20 17/20,17/42 def,dec > "$OUT/expdec.txt" 2>&1; say "C exit=$? (expdec.txt)"
else say "C skipped (no expdec_bench binary or the box became busy)"; fi
say "END x22-gemv-microbench.v1 (X22_MICROBENCH_DONE)"
