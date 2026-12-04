#!/bin/sh
# tfa_gate.sh KIND SPECNUM ARMS : guarded quality gate of the T-B arms (stage tfa-b1g / tfa-b2g). NOT RUN.  Modelled on q20/qg_q20.sh and tg_q20.sh (audited on the PC, never run on the box).
#   KIND: qg (token forcing, --near-tol class A..D) | tg (task gate default set, 18 tasks x 5 reps) | tgh (history set, 100 tasks x 3 reps, tasks only)
#   SPECNUM: 1451 (IQ2_XS) or 1452 (IQ3_S arena, run under CAP=58G).   ARMS: comma list of lossy arms to gate against 'ref' (e.g. ecap0,wb15)
# GUARD: waits for the owner go-marker state-tfa/<stage>.go (TFA_GO_WAIT_S, default 600 s, then rc 97 = .failed; release = create the marker, delete the .failed marker). Never create the marker without the owner
#   or the plan's precondition (the speed screen showed >= +5% edit for the arm).
# Results: $D/results/<stage>*.  Estimates (label ESTIMATE, from the IQ3_S gates T-2062/T-2066: qg ~55-65 min for 4 starts, tg 15-20 min, tgh 50-65 min for 2 arms).
. "${TFA_COMMON:-$(dirname "$0")/tfa_common.sh}"
KIND=${1:-qg}; NUM=${2:-1451}; ARMS=${3:-ecap0,wb15}
ST=tfa-gate-$KIND-$NUM
GO=$S/$ST.go; w=0
while [ ! -f "$GO" ]; do [ $w -lt "${TFA_GO_WAIT_S:-600}" ] || fail $ST 97 "no go marker $GO"; sleep "${TFA_POLL_S:-30}"; w=$((w + ${TFA_POLL_S:-30})); done
case "$NUM" in 1451) SPEC=$T/specs/1451-tfa-b1-iq2xs-ecap-vs-wbudget.json;; 1452) SPEC=$T/specs/1452-tfa-b2-iq3s-arena-ecap-vs-wbudget.json;; *) fail $ST 2 "bad spec num";; esac
sh "$T/tfa_pre.sh" $ST nvme25 "bin:$D/build-q20/strata" "file:$SPEC" rc0:q20r2make.rc || exit $?
. "$D/env-p24.sh" || fail $ST 2 "env-p24.sh"
G=$R/$ST-gates; mkdir -p "$G"
GS=$G/gate-spec.json
python3 "$T/tfa_gatespec.py" "$SPEC" "$GS" "$ARMS" || fail $ST 2 "gate spec"
# the gate harness reads each arm's engine log from config.log: one fresh file per arm
python3 - "$GS" "$G" <<'PY' || fail $ST 2 "log paths"
import json, sys
g = json.load(open(sys.argv[1]))
for n, a in g["arms"].items():
    a.setdefault("config", {})["log"] = "%s/engine-%s.log" % (sys.argv[2], n)
json.dump(g, open(sys.argv[1], "w"), indent=1)
PY
[ "$NUM" = 1452 ] && export CAP=58G
unset STRATA_RAM_KEEP_GIB
O=$R/$ST
case "$KIND" in
  qg)  SET=bench/quality/set-v2.json
       $ABTEST_PYTHON tools/pancake/quality_gate.py "$GS" --out "$O" --set "$SET" --dry-run > "$R/$ST.dry.txt" 2>&1 || { cat "$R/$ST.dry.txt"; fail $ST 2 "gate plan"; }
       timeout -k 100 12000 $ABTEST_PYTHON tools/pancake/quality_gate.py "$GS" --out "$O" --set "$SET" --near-tie > "$R/$ST.stdout" 2>&1; rc=$?;;
  tg|tgh) if [ "$KIND" = tgh ]; then TASKS=$D/gates-iq3s/repo-history.json; XTRA="--limit 100 --tasks-only"; REPS=3; else TASKS=bench/tasks/default.json; XTRA=""; REPS=5; fi
       [ -f "$TASKS" ] || fail $ST 2 "no task set $TASKS"
       $ABTEST_PYTHON tools/pancake/task_gate.py "$GS" --tasks "$TASKS" --reps $REPS $XTRA --no-base-repeat --dry-run > "$R/$ST.dry.txt" 2>&1 || { cat "$R/$ST.dry.txt"; fail $ST 2 "gate plan"; }
       timeout -k 100 14400 $ABTEST_PYTHON tools/pancake/task_gate.py "$GS" --out "$O" --tasks "$TASKS" --reps $REPS $XTRA --no-base-repeat > "$R/$ST.stdout" 2>&1; rc=$?;;
  *) fail $ST 2 "bad KIND";;
esac
echo $rc > "$R/$ST.rc"
for f in "$O"/*.verdict.txt "$O"/REPORT.txt; do [ -f "$f" ] && cp "$f" "$R/$ST-$(basename "$f")"; done
echo "$ST DONE rc=$rc"; exit $rc
