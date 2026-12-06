#!/bin/sh
# q20r2trace.sh (stage q20r2trace): Q2_0 routing + router-weight trace for the offline simulators (draftskip_sim.py, hotup_sim.py, the pancake-sim policies).  NOT RUN.
# Replaces q20r2_trace.sh (in $D/q20r2/), which could not run: (a) it needs $D/q20r2/pancake-q20-trace.json "written by the coordinator" (never written), (b) it ran the stock build-p24 binary, and
# (c) conv_trace.py has two stale paths in the current tree (see q20r2_conv_trace.py).  Here: the preset is resolved from the q20-ref arm of spec 1303 (build-q20 binary, same flags),
# conv_trace runs from the q20-r2 worktree $D/q20wt through the wrapper, with STRATA_WINDOW_TRACE (+ _WEIGHTS=1) and --dump-routing.  One served engine, ~10 min est. (label ESTIMATE).
# Output: $D/q20build/trace/q20.stwt (window trace with weights), q20.trace (routing, unit weights), q20.requests.json, q20.engine.log, cfg.json.  Last line: Q20R2TRACE_DONE rc=N
# Guards: q20r2make rc 0, the Q2_0 shard a REAL file (not the HDD symlink) + state-q20/ret.ok, free disk >= 25 GiB (the trace file is capped by STRATA_WINDOW_TRACE_MAX_MB, set below).
D=/home/dan/clone-of-d/pancake-box/leads-test
OUT=$D/q20build/trace; R=$D/results
SHARD=/home/dan/clone-of-d/Strata-data/models/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
WT=$D/q20wt
fail() { echo "ERROR q20r2trace: $2"; echo "$1" > "$R/q20r2trace.rc"; echo "Q20R2TRACE_DONE rc=$1"; exit "$1"; }
mkdir -p "$OUT" "$R"
[ "$(cat "$R/q20r2make.rc" 2>/dev/null)" = 0 ] || fail 2 "q20r2make did not finish with rc 0 (results/q20r2make.rc)"
[ -x "$D/build-q20/strata" ] || fail 2 "$D/build-q20/strata missing"
[ -L "$SHARD" ] && fail 2 "shard is a symlink (parked on the HDD): run q20ret first"
[ -f "$SHARD" ] && [ -f "$D/state-q20/ret.ok" ] || fail 2 "no real shard file or no state-q20/ret.ok (q20ret not run)"
[ -f "$WT/tools/pancake/conv_trace.py" ] || fail 2 "$WT/tools/pancake/conv_trace.py missing"
free_gb=$(df -BG --output=avail /home/dan/clone-of-d | tail -1 | tr -dc 0-9)
[ "$free_gb" -ge 25 ] || fail 3 "free disk ${free_gb} GB < 25 GB floor"
if pgrep -f "[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[t]une_hipblaslt" >/dev/null 2>&1; then fail 3 "the box is busy: not starting"; fi
. $D/env-p24.sh    # ROCm 10.0 env (core-10.0), ABTEST_PYTHON, TMPDIR; cd is changed below
PYBIN=${ABTEST_PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1
python3 "$D/q20build/q20r2_trace_cfg.py" "$WT" "$D/q20build/1303-q20r2-ecap.json" q20-ref "$OUT/cfg.json" || fail 4 "cannot resolve the q20-ref preset"
cd "$WT" || fail 2 "cd $WT"
STRATA_WINDOW_TRACE_WEIGHTS=1 STRATA_WINDOW_TRACE_MAX_MB=${TRACE_MAX_MB:-2048} \
  "$PYBIN" "$D/q20build/q20r2_conv_trace.py" "$WT" "$OUT/cfg.json" "$OUT" --max-new 384 --tag q20 --window-trace "$OUT/q20.stwt"
rc=$?
ls -l "$OUT" 2>/dev/null
[ $rc -eq 0 ] && [ -s "$OUT/q20.stwt" ] || fail 5 "conv_trace rc=$rc or no q20.stwt (see $OUT/q20.engine.log)"
echo 0 > "$R/q20r2trace.rc"
echo "Q20R2TRACE_DONE rc=0"; exit 0
