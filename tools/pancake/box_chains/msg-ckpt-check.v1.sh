#!/bin/sh
# LEADS.md Part X X8: the exactness check of STRATA_MSG_CKPT_TAIL=4096 on the box (terminal/tools/msg_ckpt_check.py, spec 510): teacher-forced log-probabilities of the first 64 reply
# tokens after a cold read, a plain reuse and a reuse with the message checkpoint; three engine starts a run, two runs.  NEW file; never edits or kills anything, never deletes a file.
# IDLE ONLY: refuses (exit 3) while a busy-pattern process runs, does not wait.  pancake.service must be stopped by the box agent before (the check starts its own engines).
#   sh tools/pancake/box_chains/msg-ckpt-check.v1.sh [SRC_TREE]
#   SRC_TREE default /home/dan/clone-of-d/src/Strata-win (synced with tar xmf from branch port/v0223-leads-coder, mtimes reset; the engine must be the build with the `message checkpoint` log line)
# Output: /home/dan/auto-runs/msgckpt-<timestamp>/{run1,run2}/ (rows.json, the three engine logs, the printed verdict in run*.txt).  Ends with the line MSG_CKPT_CHECK_DONE.
# Exit code of each run: 0 PASS, 1 FAIL, 2 INERT or an error (the verdict line is the last line of run*.txt).
SRC=${1:-/home/dan/clone-of-d/src/Strata-win}
TS=$(date +%Y%m%d_%H%M%S)
OUT=/home/dan/auto-runs/msgckpt-$TS
PY=${PY:-$SRC/.venv/bin/python}
[ -x "$PY" ] || PY=${ABTEST_PYTHON:-python3}
export LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0}
busy() { pgrep -f "[c]make --build|[n]inja|[c]lang|[c]c1plus|[c]test|[a]btest.py|[t]ask_[g]ate.py|[r]eplay_turns.py|[n]ight_queue.py|[s]erve/server.py|[s]trata --serve|[b]ench-sweep|[b]ench-sched|[r]un-queue-us|[w]in-chain[A-Za-z0-9]*\.sh|[m]sg_ckpt_check" >/dev/null; }
if busy; then
  echo "REFUSED $(date +%F_%T): a busy-pattern process is running; the check needs an idle box. Nothing was done." >&2
  exit 3
fi
mkdir -p "$OUT" || exit 2
L=$OUT/chain.log
say() { echo "$(date +%T) $*" >> "$L"; echo "$*"; }
freekb() { df -Pk "$1" | awk 'NR==2{print $4}'; }
say "START msg-ckpt-check.v1 src=$SRC out=$OUT python=$PY"
[ -f "$SRC/terminal/tools/msg_ckpt_check.py" ] || { say "FATAL the tree $SRC has no terminal/tools/msg_ckpt_check.py: sync port/v0223-leads-coder first (tar xmf, mtimes reset)"; exit 2; }
[ "$(freekb /)" -gt 2097152 ] || { say "SKIPPED: / has less than 2 GB free ($(freekb /) KB); nothing deleted"; exit 2; }
for i in 1 2; do
  busy && { say "the box became busy before run $i: stopped"; break; }
  "$PY" "$SRC/terminal/tools/msg_ckpt_check.py" run --spec "$SRC/bench/specs/510-v0223-x8-msg-ckpt-exactness.json" --out "$OUT/run$i" > "$OUT/run$i.txt" 2>&1
  say "run $i exit=$? ($(tail -n 1 "$OUT/run$i.txt"))"
done
say "END msg-ckpt-check.v1 (MSG_CKPT_CHECK_DONE)"
