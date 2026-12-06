#!/bin/sh
# tg_q20.sh - Q2_0 task gate (stages tgq20 / tgq20h).  Prepared on the PC 2026-12-03 from tg_iq3s.sh, NOT RUN, NOT queued.
# Same spec and arms as qg_q20.sh (ref / ecap), one fresh server per arm, ref once (--no-base-repeat).
# TG_SET=default: bench/tasks/default.json, 18 tasks x 5 reps = 90 runs per arm (a smoke check at the ceiling on IQ2_XS: it cannot show a small loss; Q2_0 is weaker, so the ceiling may not hold: a first real look).
#                 Estimate (NOT measured; IQ3_S est. 25-30 min for 4 arms): 2 arms ~ 15-20 min.
# TG_SET=history: $D/gates-iq3s/repo-history.json (the IQ3_S gate folder on the box, 150 code_edit tasks, rev 0dd7ef2e8151), --limit 100 --reps 3 --tasks-only: the discriminating run (T-305 power note).
#                 Estimate (NOT measured; IQ3_S est. 95-120 min for 4 arms, 300 runs per arm): 2 arms ~ 50-65 min.
# Overrides: TG_LIMIT, TG_REPS.  Results: $D/results/tgq20*.txt (history: tgq20h*).
. /home/dan/clone-of-d/pancake-box/leads-test/env-p24.sh || exit 1
G=$D/q20; R=$D/results; SPEC=$G/q20-gate-spec.json; HIST=$D/gates-iq3s/repo-history.json
DATA_SHARD=/home/dan/clone-of-d/Strata-data/models/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
mkdir -p "$R/q20-gates" || exit 1
unset STRATA_RAM_KEEP_GIB CAP
if [ "${TG_SET:-default}" = history ]; then
  L=tgq20h; TASKS=$HIST; XTRA="--limit ${TG_LIMIT:-100} --tasks-only"; REPS=${TG_REPS:-3}
else
  L=tgq20; TASKS=bench/tasks/default.json; XTRA=""; REPS=${TG_REPS:-5}
fi
O=$R/$L
[ ! -L "$DATA_SHARD" ] && [ -f "$DATA_SHARD" ] || { echo "Q2_0 shard missing or a symlink to the HDD (stage q20ret not done)" > "$R/$L.stdout"; echo 2 > "$R/$L.rc"; exit 2; }
[ -f "$SPEC" ] && [ -f "$TASKS" ] || { echo "missing $SPEC or $TASKS" > "$R/$L.stdout"; echo 2 > "$R/$L.rc"; exit 2; }
# the engine logs of this stage start empty (the config's log file is appended to by every start)
for a in ref ecap; do : > "$R/q20-gates/engine-$a.log"; done
# plan + checker check (no server): every checker passes its reference answer and fails its wrong one
$ABTEST_PYTHON tools/pancake/task_gate.py "$SPEC" --tasks "$TASKS" --reps $REPS $XTRA --no-base-repeat --dry-run > "$R/$L.dry.txt" 2>&1 || { echo 2 > "$R/$L.rc"; cat "$R/$L.dry.txt"; exit 2; }
timeout -k 100 12000 $ABTEST_PYTHON tools/pancake/task_gate.py "$SPEC" --out "$O" --tasks "$TASKS" --reps $REPS $XTRA --no-base-repeat > "$R/$L.stdout" 2>&1
rc=$?
echo $rc > "$R/$L.rc"
[ -f "$O/REPORT.txt" ] && cp "$O/REPORT.txt" "$R/$L-report.txt"
$ABTEST_PYTHON "$G/gate_summary_q20.py" tg "$O" "$R" $L >> "$R/$L.stdout" 2>&1
echo "TGQ20_DONE rc=$rc set=${TG_SET:-default}" >> "$R/$L.stdout"
exit $rc
