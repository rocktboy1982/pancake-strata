#!/bin/sh
# tg_iq3s.sh - IQ3_S task gate (stage tgiq3s).  Prepared on the PC 2026-12-03, NOT RUN.
# Same spec and arms as qg_iq3s.sh (ref / ecap-res / arena-exact / arena-ecap), one fresh server per arm, ref once (--no-base-repeat as tg535/tg700).
# TG_SET=default (default): bench/tasks/default.json, 18 tasks x 5 reps = 90 runs per arm: the precedent set (36/36 at ceiling on IQ2_XS: a smoke check, it cannot show a small loss).  ~25-30 min.
# TG_SET=history: $G/repo-history.json (150 code_edit tasks; copy of integration/leads-v2:bench/tasks/repo-history.json, rev 0dd7ef2e8151), --limit 100 --reps 3 --tasks-only:
#                 the discriminating run (power note T-305: 100x5 tasks-only passes an identical arm 72%, rejects a 10-pt loss 67%).  ~95-120 min (estimate, see report).
# Overrides: TG_LIMIT, TG_REPS.  No .go guard.  Results: $D/results/tgiq3s*.txt (TG_SET=history: tgiq3sh*).
. /home/dan/clone-of-d/pancake-box/leads-test/env-p24.sh || exit 1
G=$D/gates-iq3s; R=$D/results; SPEC=$G/iq3s-gate-spec.json
mkdir -p "$R/iq3s-gates" || exit 1
export CAP=58G
unset STRATA_RAM_KEEP_GIB
if [ "${TG_SET:-default}" = history ]; then
  L=tgiq3sh; TASKS=$G/repo-history.json; XTRA="--limit ${TG_LIMIT:-100} --tasks-only"; REPS=${TG_REPS:-3}
else
  L=tgiq3s; TASKS=bench/tasks/default.json; XTRA=""; REPS=${TG_REPS:-5}
fi
O=$R/$L
[ -f "$SPEC" ] && [ -f "$TASKS" ] || { echo "missing $SPEC or $TASKS" > "$R/$L.stdout"; echo 2 > "$R/$L.rc"; exit 2; }
# the engine logs of this stage start empty (the config's log file is appended to by every start)
for a in ref ecap-res arena-exact arena-ecap; do : > "$R/iq3s-gates/engine-$a.log"; done
# plan + checker check (no server): every checker passes its reference answer and fails its wrong one
$ABTEST_PYTHON tools/pancake/task_gate.py "$SPEC" --tasks "$TASKS" --reps $REPS $XTRA --no-base-repeat --dry-run > "$R/$L.dry.txt" 2>&1 || { echo 2 > "$R/$L.rc"; cat "$R/$L.dry.txt"; exit 2; }
timeout -k 100 12000 $ABTEST_PYTHON tools/pancake/task_gate.py "$SPEC" --out "$O" --tasks "$TASKS" --reps $REPS $XTRA --no-base-repeat > "$R/$L.stdout" 2>&1
rc=$?
echo $rc > "$R/$L.rc"
[ -f "$O/REPORT.txt" ] && cp "$O/REPORT.txt" "$R/$L-report.txt"
$ABTEST_PYTHON "$G/gate_summary.py" tg "$O" "$R" $L >> "$R/$L.stdout" 2>&1
echo "TGIQ3S_DONE rc=$rc set=${TG_SET:-default}" >> "$R/$L.stdout"
exit $rc
