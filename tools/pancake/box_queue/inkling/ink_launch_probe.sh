#!/bin/sh
# ink_launch_probe.sh (stage inklaunchprobe): compile and run ink_launch_probe.cpp (serial-dependency latency floor of the 7900 XT: N dependent kernels plain / in a HIP graph /
# fused into one persistent kernel with an atomics grid barrier / cooperative launch).  No model, no engine; ~1 min GPU time.  Box job, NOT RUN (PC session 2026-12-03).
# Needs: $D/inkling/ink_launch_probe.cpp (scp it beside the other Inkling scripts).  Compiler: INK_ROCM (default /opt/rocm/core-10.0) hipcc, -O3 --offload-arch=gfx1100.
# Builds into the NEW folder $D/inkling/probe/ (nothing else is touched).  Runs (one process each, output appended to one file):
#   A: --grid 96 --bytes 0,1048576,4194304,16777216,33554432      (96 = 24 heads x 4 KV splits, the decode attention grid; bytes = weights streamed per stage)
#   B: --grid G --bytes 0   for G in 24 48 84 192 576              (barrier cost against block count; a G above the co-resident capacity is refused by the program)
# Output: $RES/ink_launch_probe.txt (full table), $RES/ink_launch_probe.csv (the CSV, lines of the programs), last line INKLAUNCHPROBE_DONE rc=N.
D=/home/dan/clone-of-d/pancake-box/leads-test
IK=$D/inkling
RES=$D/results/ink
INK_ROCM=${INK_ROCM:-/opt/rocm/core-10.0}
SRC=$IK/ink_launch_probe.cpp
PD=$IK/probe
OUTT=$RES/ink_launch_probe.txt
finish() { echo "INKLAUNCHPROBE_DONE rc=$1"; echo "$1" > "$RES/inklaunchprobe.rc"; exit "$1"; }
mkdir -p "$RES" "$PD" "$D/tmp"
[ -f "$SRC" ] || { echo "ERROR: $SRC missing"; finish 2; }
[ -x "$INK_ROCM/bin/hipcc" ] || { echo "ERROR: no $INK_ROCM/bin/hipcc"; finish 2; }
export PATH=$INK_ROCM/bin:$PATH LD_LIBRARY_PATH=$INK_ROCM/lib ROCM_PATH=$INK_ROCM HIP_VISIBLE_DEVICES=0 TMPDIR=$D/tmp
EXE=$PD/ink_launch_probe
echo "$(date '+%F %T') compile with $INK_ROCM"
"$INK_ROCM/bin/hipcc" -O3 --offload-arch=gfx1100 -o "$EXE" "$SRC" > "$PD/compile.log" 2>&1 || { echo "ERROR: compile failed: $(tail -5 "$PD/compile.log" | tr '\n' ' ' | cut -c1-400)"; finish 2; }
{ echo "ink_launch_probe, ROCm $INK_ROCM, $(date)"; uname -r; rocm-smi --showproductname --showclocks 2>&1 | grep -E "Card Series|sclk|mclk|fclk" | head -5; } > "$OUTT"
rc_all=0
echo "== A: grid 96, bytes per stage 0..32 MiB" >> "$OUTT"
timeout -k 30 900 "$EXE" --grid 96 --bytes 0,1048576,4194304,16777216,33554432 >> "$OUTT" 2>&1 || rc_all=1
for G in 24 48 84 192 576; do
  echo "== B: grid $G, bytes 0 (barrier cost)" >> "$OUTT"
  timeout -k 30 300 "$EXE" --grid "$G" --bytes 0 --n 1,8,64 >> "$OUTT" 2>&1 || echo "(grid $G: nonzero exit, see above)" >> "$OUTT"
done
grep '^CSV,' "$OUTT" > "$RES/ink_launch_probe.csv"
# short table on the screen
grep -E '^device|^single tiny|^ +[0-9]+ +(1|8|64) \||marginal|^==' "$OUTT" | cut -c1-200
grep -c 'match' "$OUTT" >/dev/null
bad=$(awk -F'|' '/^ +[0-9]+ +[0-9]+ \|/ {n=$NF+0; if (n!=1) b++} END{print b+0}' "$OUTT")
echo "rows with match!=1: $bad (must be 0: all variants compute the same vector)"
[ "$bad" -eq 0 ] || rc_all=1
finish $rc_all
