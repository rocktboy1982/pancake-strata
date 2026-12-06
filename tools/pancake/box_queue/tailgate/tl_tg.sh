#!/bin/sh
# tl_tg.sh PACK [default|history]  (PACK = iq2xs | iq3s) - TAIL-SKIP task gate (stages tl-iq2-tg, tl-iq2-tgh, tl-iq3-tg, tl-iq3-tgh).  Prepared on the PC 2026-12-04 from wbg/wbg_tg.sh + dm/dm_run.sh (dmtg), NOT RUN, NOT queued.
# Same spec, arms (TL_ARMS, default ref,ecap,tail7,tail4) and same-binary rule as tl_qg.sh (all arms build-dm), one fresh server per arm, ref once (--no-base-repeat).
# default: bench/tasks/default.json (positives tree copy), 18 tasks x 5 reps = 90 runs per arm: a CEILING smoke check (dmtg: ref 100%, so it cannot show a small loss).
# history: $D/gates-iq3s/repo-history.json (150 code_edit tasks, rev 0dd7ef2e8151), --limit TL_TG_LIMIT (100) --reps TL_TG_REPS (3) --tasks-only = 300 runs per arm: THE DISCRIMINATING RUN (run for both packs).
# Estimates (labelled): iq3s MEASURED: tgiq3s 18.9 min for 4 arms (4.7/arm), tgiq3sh 97 min for 4 arms (24/arm, 2026-12-03); Q2_0 MEASURED wbg-q20-tgh 50 min for 3 arms (17/arm).  iq2xs: dmtg ran the default set in <= 14 min for 5 arms (20:30-20:44);
#   history on iq2xs is UNMEASURED: assume 15-24 min per arm.  default 4 arms: iq3s 19-24 min, iq2xs 12-20; history 4 arms: iq3s 95-105 min, iq2xs 60-96 min; each extra arm +5-6 (default) / +17-27 (history).
# Results: $D/results/tl-<iq2|iq3>-tg[h]*; engine logs $D/results/tl-gates/engine-<LABEL>-<arm>.log (per stage label: a later stage never clears them).
set -u
TL_HERE=$(cd "$(dirname "$0")" && pwd)
[ -f "${TL_ENVFILE:-/home/dan/clone-of-d/pancake-box/leads-test/env-p24.sh}" ] || { echo "no env file"; exit 2; }
set +u; . "${TL_ENVFILE:-/home/dan/clone-of-d/pancake-box/leads-test/env-p24.sh}" || exit 1; set -u
. "$TL_HERE/tl_common.sh"
PACK=${1:-}; tl_pack "$PACK"
KIND=${2:-default}
case "$PACK:$KIND" in
  iq2xs:default) LABEL=tl-iq2-tg;;  iq2xs:history) LABEL=tl-iq2-tgh;;
  iq3s:default)  LABEL=tl-iq3-tg;;  iq3s:history)  LABEL=tl-iq3-tgh;;
  *) echo "usage: $0 iq2xs|iq3s [default|history]"; exit 2;;
esac
O=$R/$LABEL
if [ "$KIND" = history ]; then TASKS=$TASKS_HIST; XTRA="--limit ${TL_TG_LIMIT:-100} --tasks-only"; REPS=${TL_TG_REPS:-3}; TMO=${TL_TGH_TIMEOUT:-18000}
else TASKS=$TASKS_DEFAULT; XTRA=""; REPS=${TL_TG_REPS:-5}; TMO=${TL_TG_TIMEOUT:-12000}; fi
tl_guards "$LABEL"
[ -f "$TASKS" ] || tl_fail "$LABEL" 2 "missing task set $TASKS"
PY=${ABTEST_PYTHON:-python3}
mkdir -p "$O" || exit 1
sha1sum "$EXE" > "$R/$LABEL.exe.sha1" 2>&1
$PY "$W/tl_spec.py" "$SPEC_SRC" "$O/spec.json" "$ARMS" "$R/tl-gates" "$LABEL" "$EXE" > "$R/$LABEL.spec.txt" 2>&1 || { cat "$R/$LABEL.spec.txt"; tl_fail "$LABEL" 2 "spec cut failed"; }
SPEC=$O/spec.json
cd "$TREE" || tl_fail "$LABEL" 2 "cannot cd $TREE"
for a in $(echo "$ARMS" | tr ',' ' '); do : > "$R/tl-gates/engine-$LABEL-$a.log"; done
# plan + checker check (no server): every checker passes its reference answer and fails its wrong one
# shellcheck disable=SC2086
$PY tools/pancake/task_gate.py "$SPEC" --tasks "$TASKS" --reps $REPS $XTRA --no-base-repeat --dry-run > "$R/$LABEL.dry.txt" 2>&1 || { cat "$R/$LABEL.dry.txt"; tl_fail "$LABEL" 2 "task gate dry run failed"; }
[ "${TL_DRYONLY:-}" = 1 ] && { echo "TL_DRYONLY ok: $LABEL plan check passed, no server started"; tail -12 "$R/$LABEL.dry.txt"; exit 0; }
# shellcheck disable=SC2086
timeout -k 100 "$TMO" $PY tools/pancake/task_gate.py "$SPEC" --out "$O/run" --tasks "$TASKS" --reps $REPS $XTRA --no-base-repeat > "$R/$LABEL.stdout" 2>&1
rc=$?
echo $rc > "$R/$LABEL.rc"
[ -f "$O/run/REPORT.txt" ] && cp "$O/run/REPORT.txt" "$R/$LABEL-report.txt"
sha1sum "$EXE" >> "$R/$LABEL.exe.sha1" 2>&1
$PY "$W/tl_summary.py" tg "$O/run" "$R" "$LABEL" "$TAG" "$ARMS" "$LABEL" >> "$R/$LABEL.stdout" 2>&1
grep -q "PROOF PROBLEM" "$R/$LABEL-summary.txt" 2>/dev/null && PROOF=PROBLEM || PROOF=ok   # an INERT arm is not a result (rc stays the gate rc: judge from the summary)
echo "TLTG_DONE rc=$rc proof=$PROOF pack=$PACK set=$KIND arms=$ARMS" >> "$R/$LABEL.stdout"
exit $rc
