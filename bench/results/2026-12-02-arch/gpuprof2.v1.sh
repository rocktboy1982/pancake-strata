#!/bin/sh
# gpuprof2.v1.sh - decode census of the STACK config under rocprofv3 (architecture review 2026-12-02).  Box job, idle box only, NOT RUN yet.
# Adapted from tools/pancake/box_chains/gpu-profile-cleanexit.v1.sh (original untouched).  What changed: the driver is profile_driver_stack.py (stack env + args,
# short and 32K DECODE phases) and the analysis is analyze_decode_census.py (windows, busy/gap, launches per window), plus the original top-20 table.
# Parameters (environment): LT (default /home/dan/clone-of-d/pancake-box/leads-test), EXE (default $LT/build-mrg/strata), ROCM, OUT (default $LT/results/gpuprof2),
#   PY, CONTROL (1 = also run the stock preset, no stack, as a control: second engine load, +about 12 min; default 1).
# Pass names: p1-stack (stack config), p1-stock (control).  Each: rocprofv3 --kernel-trace -> driver (warm-up, short prefill+decode, 32K prefill+decode, QUIT).
# Time: engine load about 5 min + 32K read ~12 s + 2 x 192 decode tokens per pass; plan 12 min per pass.  Ends with GPUPROF2_DONE (or ERROR ...).
# HOW TO READ results/gpuprof2/p1-stack/census.txt (and p1-stock/census.txt for the control), per decode phase (decode_short, decode32k):
#   - per WINDOW busy ms vs the ~8-11 ms memory floor: busy near the floor = GPU memory bound; busy well above = slow kernels.
#   - per WINDOW gap ms (GPU idle inside a window) and the gap histogram: many <20 us gaps = launch latency / small kernels, a few >=100 us = syncs, waiting for
#     the CPU experts or a copy.  idle between windows = host work (sampling, drafter).  wall = busy + gap (+ idle between windows is outside it).
#   - launches per window (and per layer = /48, an average: the trace has no layer markers): x ~5 us is the pure launch cost; a kernel at 48 / 36 / 12 per window
#     validates the window count (48 layers, 36 GDN, 12 full attention).  The window count must be the same for the wgap values 500 / 1000 / 2000 us.
#   - top kernels by time with launches per window (decode_short vs decode32k shows what grows with the context).
#   Kernel tracing adds a little per dispatch: shares and gaps are comparable between the two runs, tok/s are not absolute.
LT=${LT:-/home/dan/clone-of-d/pancake-box/leads-test}
EXE=${EXE:-$LT/build-mrg/strata}
ROCM=${ROCM:-/opt/rocm/core-10.0}
OUT=${OUT:-$LT/results/gpuprof2}
PY=${PY:-/home/dan/clone-of-d/Strata-win/.venv/bin/python}
[ -x "$PY" ] || PY=python3
CONTROL=${CONTROL:-1}
HERE=$(cd "$(dirname "$0")" && pwd)
BC=$HERE/../../../tools/pancake/box_chains
RP=$ROCM/bin/rocprofv3
[ -x "$EXE" ] || { echo "ERROR gpuprof2: no engine at $EXE"; exit 2; }
[ -x "$RP" ] || { echo "ERROR gpuprof2: no rocprofv3 at $RP"; exit 2; }
[ -f "$BC/analyze_kernel_trace.py" ] || { echo "ERROR gpuprof2: no $BC/analyze_kernel_trace.py (run the script from the synced worktree)"; exit 2; }
if pgrep -f "[n]inja|[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[c]test|[t]une_hipblaslt|[r]ocprof" >/dev/null 2>&1; then echo "ERROR gpuprof2: the box is busy: not starting"; exit 2; fi
export LD_LIBRARY_PATH="$ROCM/lib:$LD_LIBRARY_PATH"
run_pass() {   # $1 = name, $2 = extra driver flag ("--stack" or "")
  P=$OUT/$1
  mkdir -p "$P" || { echo "ERROR gpuprof2: cannot create $P"; return 2; }
  echo "gpuprof2: pass $1 ($2) -> $P"
  # shellcheck disable=SC2086
  "$RP" --kernel-trace --stats --output-format csv -d "$P" -o prof -- \
    "$PY" "$HERE/profile_driver_stack.py" --exe "$EXE" --rocm "$ROCM" $2 --phases-out "$P/phases.json" > "$P/driver.log" 2>&1
  echo "gpuprof2: rocprofv3 rc=$? ; driver log tail: $(tail -2 "$P/driver.log" | tr '\n' ' ')"
  CSV=$(find "$P" -name '*kernel_trace.csv' | head -1)
  [ -n "$CSV" ] || { echo "ERROR gpuprof2: no *_kernel_trace.csv under $P (see $P/driver.log and $P/phases.json.engine.log)"; return 3; }
  [ -f "$P/phases.json" ] || { echo "ERROR gpuprof2: no phases.json in $P"; return 3; }
  "$PY" "$HERE/analyze_decode_census.py" "$CSV" "$P/phases.json" --json "$P/census.json" | tee "$P/census.txt"
  "$PY" "$BC/analyze_kernel_trace.py" "$CSV" "$P/phases.json" --top 20 --json "$P/top20.json" > "$P/top20.txt"
}
run_pass p1-stack --stack
if [ "$CONTROL" = "1" ]; then run_pass p1-stock ""; fi
echo "GPUPROF2_DONE (files in $OUT)"
