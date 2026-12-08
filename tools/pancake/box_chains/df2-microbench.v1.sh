#!/bin/sh
# LEADS.md Part Z2 S6 rank 4: the DFlash2 step micro-bench on the box (dflash2_small_bench: every small kernel of the drafter step in microseconds, graph-free, and the bitwise check of
# STRATA_DF2_TOPK_REG's top-k against the shared-memory one).  NEW file; never edits or kills anything, never deletes a file.  IDLE ONLY: refuses (exit 3) while a busy-pattern process runs.
#   sh tools/pancake/box_chains/df2-microbench.v1.sh [SRC_TREE] [BUILD_DIR]
#   SRC_TREE default /home/dan/clone-of-d/src/Strata-win, BUILD_DIR default /home/dan/clone-of-d/src/build-win (synced with tar xmf from port/v0223-speed, mtimes reset)
# Steps: A build dflash2_small_bench (EXCLUDE_FROM_ALL target); B run it three times with 200 repetitions, output files only.  Decision (spec 523): a variant that saves less than 0.35 ms a
# block (1 percent of a 35 ms round) is not screened.  Output: /home/dan/auto-runs/df2mb-<timestamp>/ (chain.log, bench-1..3.txt).  Ends with the line DF2_MICROBENCH_DONE.
SRC=${1:-/home/dan/clone-of-d/src/Strata-win}
BLD=${2:-/home/dan/clone-of-d/src/build-win}
TS=$(date +%Y%m%d_%H%M%S)
OUT=/home/dan/auto-runs/df2mb-$TS
CM=${CM:-/home/linuxbrew/.linuxbrew/bin/cmake}
. "$(dirname "$0")/../rocm_root.sh"   # STRATA_ROCM_ROOT, else the highest /opt/rocm/core-X.Y; one line + exit 3 when unusable
export LD_LIBRARY_PATH=$STRATA_ROCM_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0}
busy() { pgrep -f "[c]make --build|[n]inja|[c]lang|[c]c1plus|[c]test|[a]btest.py|[t]ask_[g]ate.py|[r]eplay_turns.py|[n]ight_queue.py|[s]erve/server.py|[s]trata --serve|[b]ench-sweep|[b]ench-sched|[r]un-queue-us|[w]in-chain[A-Za-z0-9]*\.sh|[d]flash2_small_bench" >/dev/null; }
if busy; then
  echo "REFUSED $(date +%F_%T): a busy-pattern process is running; the micro-bench needs an idle box. Nothing was done." >&2
  exit 3
fi
mkdir -p "$OUT" || exit 2
L=$OUT/chain.log
say() { echo "$(date +%T) $*" >> "$L"; echo "$*"; }
freekb() { df -Pk "$1" | awk 'NR==2{print $4}'; }
say "START df2-microbench.v1 src=$SRC build=$BLD out=$OUT"
[ -f "$SRC/engine/src/core/dflash2_small_bench.cpp" ] || [ -f "$SRC/src/core/dflash2_small_bench.cpp" ] || { say "FATAL no dflash2_small_bench.cpp in $SRC: sync port/v0223-speed first (tar xmf, mtimes reset)"; exit 2; }
[ "$(freekb /)" -gt 2097152 ] || { say "SKIPPED: / has less than 2 GB free; nothing deleted"; exit 2; }
say "A: build dflash2_small_bench in $BLD"
nice -n 10 "$CM" --build "$BLD" -j8 --target dflash2_small_bench >> "$L" 2>&1; rc=$?; say "A exit=$rc"
[ "$rc" -eq 0 ] || { say "ERROR: the build failed; see chain.log"; say "END df2-microbench.v1 (DF2_MICROBENCH_DONE)"; exit 1; }
BIN=$(find "$BLD" -name dflash2_small_bench -type f 2>/dev/null | head -1)
if [ -x "$BIN" ] && ! busy; then
  for i in 1 2 3; do "$BIN" 200 > "$OUT/bench-$i.txt" 2>&1; say "B run $i exit=$? (bench-$i.txt)"; done
else say "B skipped (no binary or the box became busy)"; fi
say "END df2-microbench.v1 (DF2_MICROBENCH_DONE)"
