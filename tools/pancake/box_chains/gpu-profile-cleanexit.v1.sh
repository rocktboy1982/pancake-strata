#!/bin/sh
# gpu-profile-cleanexit.v1.sh - the clean-exit rocprofv3 profile stage (LEADS.md Part T T9-T13).  Box job, idle box only, NOT RUN yet.
# Why: the earlier kernel trace produced no CSV because the harness kills the engine by signal.  Here the engine is started by profile_driver.py (GEN stdin
# protocol of terminal/tools/force_check.py) under rocprofv3, gets one cold ~64K prompt and one cold ~32K prompt + 128 decode tokens, then QUIT: it exits by
# itself and rocprofv3 writes its files.  analyze_kernel_trace.py then prints, per phase (prefill64k, prefill32k, decode32k), the top 20 kernels by total time
# (share, launches, mean us), the GPU busy time and the gaps.
# Parameters (environment): LT (default /home/dan/clone-of-d/pancake-box/leads-test), EXE (default $LT/build-prefill/strata), ROCM (default the resolved ROCm root),
#   OUT (default $LT/profile/<date-time>), PY (the harness python, else python3), PMC (default empty; "1" = a second pass with counters, below), PMC_LIST
#   (default "SQ_WAVES SQ_BUSY_CYCLES GRBM_GUI_ACTIVE"), BOX_PRESET (default the stock v0.2.23 preset of the worktree).
# Pass 1 (always): `rocprofv3 --kernel-trace --stats --output-format csv -d $OUT/p1 -o prof -- $PY profile_driver.py ...`.  Kernel trace adds a little per dispatch: the
#   times are for SHARES and GAPS, not for absolute tok/s.
# Pass 2 (PMC=1 only): `rocprofv3-avail list --pmc` is read first; only counters it names for this GPU are used; counters serialize the kernels, so pass 2 runs the
#   32K prompt + 128 decode tokens only (--long 0 is not allowed: it runs the same driver with --long 8192 --mid 32000), output in $OUT/p2.  If none of PMC_LIST is
#   listed the pass is skipped with a line saying so.
# Time: NOT MEASURED; engine load about 5 min + 64K read (~25 s) + 32K read (~12 s) + 128 tokens; plan 15 min for pass 1.  Writes only into $OUT.
# Ends with GPU_PROFILE_DONE (or ERROR ...).   Run:   sh ./gpu-profile-cleanexit.v1.sh
LT=${LT:-/home/dan/clone-of-d/pancake-box/leads-test}
EXE=${EXE:-$LT/build-prefill/strata}
. "$(dirname "$0")/../rocm_root.sh"   # STRATA_ROCM_ROOT, else the highest /opt/rocm/core-X.Y; one line + exit 3 when unusable
ROCM=${ROCM:-$STRATA_ROCM_ROOT}
OUT=${OUT:-$LT/profile/$(date +%Y%m%d-%H%M%S)}
PY=${PY:-/home/dan/clone-of-d/Strata-win/.venv/bin/python}
[ -x "$PY" ] || PY=python3
PMC=${PMC:-}
PMC_LIST=${PMC_LIST:-SQ_WAVES SQ_BUSY_CYCLES GRBM_GUI_ACTIVE}
HERE=$(cd "$(dirname "$0")" && pwd)
RP=$ROCM/bin/rocprofv3
[ -x "$EXE" ] || { echo "ERROR gpu-profile: no engine at $EXE"; exit 2; }
[ -x "$RP" ] || { echo "ERROR gpu-profile: no rocprofv3 at $RP"; exit 2; }
if pgrep -f "[n]inja|[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[c]test|[t]une_hipblaslt|[r]ocprof" >/dev/null 2>&1; then echo "ERROR gpu-profile: the box is busy: not starting"; exit 2; fi
mkdir -p "$OUT/p1" || { echo "ERROR gpu-profile: cannot create $OUT"; exit 2; }
export LD_LIBRARY_PATH="$ROCM/lib:$LD_LIBRARY_PATH"
echo "gpu-profile: pass 1 (kernel trace) -> $OUT/p1"
"$RP" --kernel-trace --stats --output-format csv -d "$OUT/p1" -o prof -- \
  "$PY" "$HERE/profile_driver.py" --exe "$EXE" --rocm "$ROCM" --phases-out "$OUT/p1/phases.json" > "$OUT/p1/driver.log" 2>&1
echo "gpu-profile: rocprofv3 rc=$? ; driver log tail: $(tail -2 "$OUT/p1/driver.log" | tr '\n' ' ')"
CSV=$(find "$OUT/p1" -name '*kernel_trace.csv' | head -1)
[ -n "$CSV" ] || { echo "ERROR gpu-profile: no *_kernel_trace.csv under $OUT/p1 (the engine did not exit cleanly? see $OUT/p1/driver.log and $OUT/p1/phases.json.engine.log)"; exit 3; }
[ -f "$OUT/p1/phases.json" ] || { echo "ERROR gpu-profile: no phases.json (the driver stopped early)"; exit 3; }
"$PY" "$HERE/analyze_kernel_trace.py" "$CSV" "$OUT/p1/phases.json" --top 20 --json "$OUT/p1/top20.json" | tee "$OUT/p1/top20.txt"
if [ -n "$PMC" ] && [ "$PMC" != "0" ]; then
  "$ROCM/bin/rocprofv3-avail" list --pmc > "$OUT/pmc-avail.txt" 2>&1
  USE=""
  for c in $PMC_LIST; do grep -qw "$c" "$OUT/pmc-avail.txt" && USE="$USE $c"; done
  if [ -z "$USE" ]; then echo "gpu-profile: none of ($PMC_LIST) is listed by rocprofv3-avail for this GPU (see $OUT/pmc-avail.txt): pass 2 skipped"
  else
    mkdir -p "$OUT/p2"
    echo "gpu-profile: pass 2 (counters:$USE) -> $OUT/p2"
    # shellcheck disable=SC2086
    "$RP" --pmc $USE --output-format csv -d "$OUT/p2" -o prof -- \
      "$PY" "$HERE/profile_driver.py" --exe "$EXE" --rocm "$ROCM" --long 8192 --mid 32000 --phases-out "$OUT/p2/phases.json" > "$OUT/p2/driver.log" 2>&1
    echo "gpu-profile: pass 2 rc=$? ; files: $(ls "$OUT/p2" | tr '\n' ' ')"
  fi
fi
echo "GPU_PROFILE_DONE (files in $OUT)"
