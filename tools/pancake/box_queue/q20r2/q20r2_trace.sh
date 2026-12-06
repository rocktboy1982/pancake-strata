#!/bin/sh
# Collect a Q2_0 routing trace WITH router weights for the offline simulators (draftskip_sim.py, hotup_sim.py, the pancake-sim policies).
# Runs ON THE BOX as a waiter stage; NOT RUN.  One served engine, the interleaved conversation script of conv_trace.py, ~10 min.
# Output: $D/q20r2/trace/q20.stwt (window trace with weights), q20.requests.json, q20.engine.log.  Needs the Q2_0 shard on the nvme (stage q20ret).
set -u
D=/home/dan/clone-of-d/pancake-box/leads-test
OUT=$D/q20r2/trace
mkdir -p "$OUT"
[ -L /home/dan/clone-of-d/Strata-data/models/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf ] && { echo "shard is a symlink (parked): run q20ret first"; exit 2; }
[ -f $D/state-q20/ret.ok ] || { echo "no ret.ok"; exit 2; }
free_gb=$(df -BG --output=avail /home/dan | tail -1 | tr -dc 0-9)
[ "$free_gb" -ge 25 ] || { echo "disk floor"; exit 3; }
. $D/env-p24.sh
CFG=$D/q20r2/pancake-q20-trace.json      # the resolved preset of the q20-ref arm of spec 1303 (written by the coordinator from the spec; same flags, plus the two trace variables below)
[ -f "$CFG" ] || { echo "missing $CFG"; exit 2; }
cd $D/p24wt
STRATA_WINDOW_TRACE=$OUT/q20.stwt STRATA_WINDOW_TRACE_WEIGHTS=1 \
  python3 tools/pancake/conv_trace.py "$CFG" "$OUT" --max-new 384 --tag q20 --window-trace "$OUT/q20.stwt"
echo "trace done: $(ls -l $OUT/q20.stwt 2>/dev/null)"
