#!/bin/sh
# wbg_tg.sh PACK [default|history]  (PACK = q20 | iq3s) - WBUDGET task gate (stages wbg-q20-tg, wbg-q20-tgh, wbg-iq3-tg, wbg-iq3-tgh).  Prepared on the PC 2026-12-04 from q20/tg_q20.sh and gates-iq3s/tg_iq3s.sh, NOT RUN, NOT queued.
# Same spec, arms (WBG_ARMS, default ref,ecap,wb30) and same-binary rule as wbg_qg.sh (all arms build-q20), one fresh server per arm, ref once (--no-base-repeat).
# default: bench/tasks/default.json, 18 tasks x 5 reps = 90 runs per arm (a ceiling smoke check: it cannot show a small loss).  history: $D/gates-iq3s/repo-history.json (150 code_edit tasks, rev 0dd7ef2e8151),
#   --limit WBG_TG_LIMIT (100) --reps WBG_TG_REPS (3) --tasks-only: the discriminating run (300 runs per arm).
# Estimates (derived from MEASURED IQ3_S times: tgiq3s 18.9 min for 4 arms = 4.7 min/arm; tgiq3sh 97 min for 4 arms = 24 min/arm (11:18-12:55 2026-12-03); Q2_0 never ran a task gate: assumed equal, label ESTIMATE):
#   default, 3 arms = 14-20 min; history, 3 arms = 73-95 min; each extra arm +5-6 / +24-30 min.
# Results: $D/results/wbg-<q20|iq3>-tg[h]*; engine logs results/wbg-gates/engine-<tag>-<arm>.log.
set -u
WBG_HERE=$(cd "$(dirname "$0")" && pwd)
[ -f "${WBG_ENVFILE:-/home/dan/clone-of-d/pancake-box/leads-test/env-p24.sh}" ] || { echo "no env file"; exit 2; }
set +u; . "${WBG_ENVFILE:-/home/dan/clone-of-d/pancake-box/leads-test/env-p24.sh}" || exit 1; set -u
. "$WBG_HERE/wbg_common.sh"
PACK=${1:-}; wbg_pack "$PACK"
KIND=${2:-default}
case "$PACK:$KIND" in
  q20:default) LABEL=wbg-q20-tg;;  q20:history) LABEL=wbg-q20-tgh;;
  iq3s:default) LABEL=wbg-iq3-tg;; iq3s:history) LABEL=wbg-iq3-tgh;;
  *) echo "usage: $0 q20|iq3s [default|history]"; exit 2;;
esac
O=$R/$LABEL
if [ "$KIND" = history ]; then TASKS=$D/gates-iq3s/repo-history.json; XTRA="--limit ${WBG_TG_LIMIT:-100} --tasks-only"; REPS=${WBG_TG_REPS:-3}; TMO=${WBG_TGH_TIMEOUT:-18000}
else TASKS=bench/tasks/default.json; XTRA=""; REPS=${WBG_TG_REPS:-5}; TMO=${WBG_TG_TIMEOUT:-12000}; fi
wbg_guards "$LABEL"
[ -f "$TASKS" ] || wbg_fail "$LABEL" 2 "missing task set $TASKS"
PY=${ABTEST_PYTHON:-python3}
mkdir -p "$O" || exit 1
sha1sum "$EXE" > "$R/$LABEL.exe.sha1" 2>&1
$PY "$W/wbg_spec.py" "$SPEC_SRC" "$O/spec.json" "$ARMS" "$R/wbg-gates" "$TAG" "$EXE" > "$R/$LABEL.spec.txt" 2>&1 || { cat "$R/$LABEL.spec.txt"; wbg_fail "$LABEL" 2 "spec cut failed"; }
SPEC=$O/spec.json
# the engine logs of this stage start empty (the config's log file is appended to by every start)
for a in $(echo "$ARMS" | tr ',' ' '); do : > "$R/wbg-gates/engine-$TAG-$a.log"; done
# plan + checker check (no server): every checker passes its reference answer and fails its wrong one
# shellcheck disable=SC2086
$PY tools/pancake/task_gate.py "$SPEC" --tasks "$TASKS" --reps $REPS $XTRA --no-base-repeat --dry-run > "$R/$LABEL.dry.txt" 2>&1 || { cat "$R/$LABEL.dry.txt"; wbg_fail "$LABEL" 2 "task gate dry run failed"; }
# shellcheck disable=SC2086
timeout -k 100 "$TMO" $PY tools/pancake/task_gate.py "$SPEC" --out "$O/run" --tasks "$TASKS" --reps $REPS $XTRA --no-base-repeat > "$R/$LABEL.stdout" 2>&1
rc=$?
echo $rc > "$R/$LABEL.rc"
[ -f "$O/run/REPORT.txt" ] && cp "$O/run/REPORT.txt" "$R/$LABEL-report.txt"
sha1sum "$EXE" >> "$R/$LABEL.exe.sha1" 2>&1
$PY "$W/wbg_summary.py" tg "$O/run" "$R" "$LABEL" "$TAG" "$ARMS" >> "$R/$LABEL.stdout" 2>&1
grep -q "PROOF PROBLEM" "$R/$LABEL-summary.txt" 2>/dev/null && PROOF=PROBLEM || PROOF=ok   # an INERT arm is not a result (rc stays the gate rc: judge from the summary)
echo "WBGTG_DONE rc=$rc proof=$PROOF pack=$PACK set=$KIND arms=$ARMS" >> "$R/$LABEL.stdout"
exit $rc
