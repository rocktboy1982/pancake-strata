#!/bin/sh
# trn_run.sh WHAT  (WHAT = screen | qg | tg | tgh) - the work of the tail-renorm stages trnscreen / trnqg / trntg / trntgh.  PC 2026-12-04, NOT RUN, NOT queued.  Gate words live only in this file, never in a stage line.
#   screen  SCREEN group: abtest speed screen, spec 1600 (IQ2_XS stack of dmscreen), arms warmup, ref, tail7, tail7r, tail4, tail4r, ref-late (cases short, edit; TRN_CASES=short,edit,longdec32k adds the 32K case)
#   qg      GATE group: token-forcing quality gate on trn-gate-spec.json, FIXED set-v2 (what dmqg used, so the numbers compare), arms ref (scored twice = the noise), tail7, tail7r, tail4, tail4r = 6 engine starts
#   tg      GATE group: task gate, default task set (18 tasks x 5 reps), ceiling smoke check (dmtg: ref 100%)
#   tgh     GATE group: task gate, history set ($D/gates-iq3s/repo-history.json, --limit 100 --reps 3 --tasks-only): the discriminating run
# LEAN (owner 2026-12-05, lean2): PREREAD=1 changes ONLY the SCREEN group: no warmup start and no ref-late arm (default ARMS = ref,tail7,tail7r,tail4,tail4r; the spec copy loses both arms and drift_check), the pack read once, the abtest call built by
#   pf_lean.py args and checked with the harness parser, verdict by pf_verdict.py (pack trn-iq2xs).  PREREAD=1 alone = screen1 (1 start per arm; on this noisy Flash-Next stack every PROMOTE reads NEEDS-BLOCK / UNJUDGED);
#   PREREAD=1 LEAN_BLOCK=4 = confirm tier, 4 passes per start, 2 starts per arm in A B C D E E D C B A order (the in-screen floor makes a verdict possible; costs MORE minutes than the old screen).  The gate groups (qg tg tgh) are untouched.
# EVERY arm of EVERY stage runs ONE binary: $D/build-trn/strata (stage trnmake).  Server and tools run from $D/trnwt.  Arms: ref = exact; tailN = STRATA_ROUTE_TAIL_SKIP=N; tailNr = that + STRATA_ROUTE_TAIL_RENORM=1.
# Guards: results/trnmake.rc must be 0, the exe, the tree, the pack, free disk >= 25 GiB (TRN_FLOOR_GIB).  Results: $D/results/trn<what>.*, summaries trn<what>-summary.txt / -proof.txt; engine logs results/trn-logs/ (screen) and results/trn-gates/ (gates).
# A renorm arm is a result only when its engine log shows 'STRATA_ROUTE_TAIL_RENORM=1 is ON (LOSSY)' AND 'route tail renorm: N token rows' with N > 0 (trn_summary.py); otherwise it is INERT.
# Overrides for stub dry runs: TRN_D, TRN_ENVFILE, TRN_RESULTS, TRN_TREE, TRN_EXE, TRN_DATA, TRN_FLOOR_GIB, TRN_ARMS, TRN_SETV2, TRN_TASKS, TRN_HIST, TRN_DRYONLY=1 (gates: plan check only, no engine).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
W=${1:-}
case "$W" in screen|qg|tg|tgh) ;; *) echo "usage: trn_run.sh screen|qg|tg|tgh"; exit 2;; esac
ENVF=${TRN_ENVFILE:-/home/dan/clone-of-d/pancake-box/leads-test/env-p24.sh}
[ -f "$ENVF" ] || { echo "no env file $ENVF"; exit 2; }
set +u; . "$ENVF" || exit 1; set -u          # D, ABTEST_PYTHON, the ROCm environment (cd p24wt)
D=${TRN_D:-${D:-/home/dan/clone-of-d/pancake-box/leads-test}}
R=${TRN_RESULTS:-$D/results}
TREE=${TRN_TREE:-$D/trnwt}
EXE=${TRN_EXE:-$D/build-trn/strata}
DATA=${TRN_DATA:-/home/dan/clone-of-d/Strata-data}
FLOOR=${TRN_FLOOR_GIB:-25}
NVME=${TRN_NVME:-/home/dan/clone-of-d}
SETV2=${TRN_SETV2:-$D/p24wt/bench/quality/set-v2.json}
TASKS_DEFAULT=${TRN_TASKS:-$D/p24wt/bench/tasks/default.json}
TASKS_HIST=${TRN_HIST:-$D/gates-iq3s/repo-history.json}
PY=${ABTEST_PYTHON:-python3}
SHARD=$DATA/models/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
PACKDIR=$DATA/packs/iq2_xs
case "$W" in
  screen) LABEL=trnscreen; ARMS=${TRN_ARMS:-warmup,ref,tail7,tail7r,tail4,tail4r,ref-late}
          [ "${PREREAD:-0}" != 1 ] || ARMS=${TRN_ARMS:-ref,tail7,tail7r,tail4,tail4r};;
  qg)     LABEL=trnqg;     ARMS=${TRN_ARMS:-ref,tail7,tail7r,tail4,tail4r};;
  tg)     LABEL=trntg;     ARMS=${TRN_ARMS:-ref,tail7,tail7r,tail4,tail4r};;
  tgh)    LABEL=trntgh;    ARMS=${TRN_ARMS:-ref,tail7,tail7r,tail4,tail4r};;
esac
mkdir -p "$R" "$R/trn-logs" "$R/trn-gates" 2>/dev/null
fail() { echo "REFUSED $LABEL: $2" > "$R/$LABEL.stdout"; echo "$1" > "$R/$LABEL.rc"; echo "TRN_DONE $LABEL rc=$1"; cat "$R/$LABEL.stdout"; exit "$1"; }
free_gib() { df -BG --output=avail "$1" 2>/dev/null | tail -1 | tr -dc 0-9; }
# ---- guards
{ [ -f "$R/trnmake.rc" ] && grep -qx 0 "$R/trnmake.rc"; } || fail 2 "results/trnmake.rc is not 0 (stage trnmake failed or did not run)"
[ -x "$EXE" ] || fail 2 "missing executable $EXE"
[ -d "$TREE/terminal/serve" ] && [ -f "$TREE/tools/pancake/abtest.py" ] && [ -f "$TREE/tools/pancake/quality_gate.py" ] && [ -f "$TREE/tools/pancake/task_gate.py" ] || fail 2 "gate tools missing in $TREE"
for f in trn_spec.py trn_summary.py trn-gate-spec.json 1600-trn-screen.json; do [ -f "$HERE/$f" ] || fail 2 "missing $HERE/$f"; done
[ ! -L "$SHARD" ] && [ -f "$SHARD" ] || fail 2 "pack shard $SHARD missing or a symlink to the HDD"
[ -d "$PACKDIR" ] || fail 2 "pack dir $PACKDIR missing"
f=$(free_gib "$NVME"); [ "${f:-0}" -ge "$FLOOR" ] || fail 3 "free space ${f:-?} GiB on $NVME < $FLOOR GiB floor"
unset STRATA_RAM_KEEP_GIB
sha1sum "$EXE" > "$R/$LABEL.exe.sha1" 2>&1
cd "$TREE" || fail 2 "cannot cd $TREE"
# ---- screen
if [ "$W" = screen ]; then
  : > "$R/trn-logs/.touch" 2>/dev/null
  CASES=${TRN_CASES:-}
  SRC=$HERE/1600-trn-screen.json
  if [ -n "$CASES" ]; then $PY "$HERE/trn_spec.py" cases "$HERE/1600-trn-screen.json" "$R/$LABEL.spec.json" "$CASES" > "$R/$LABEL.spec.txt" 2>&1 || fail 2 "cases rewrite failed"; SRC=$R/$LABEL.spec.json; fi
  cp "$SRC" bench/specs/1600-trn-screen.json || fail 2 "cannot copy the spec into $TREE/bench/specs"
  LEAN=0; PFH=${PF_HERE:-$D/pf}
  if [ "${PREREAD:-0}" = 1 ]; then
    LEAN=1
    [ -f "$PFH/pf_lean.py" ] && [ -f "$PFH/pf_preread.sh" ] && [ -f "$PFH/pf_verdict.py" ] && [ -f "$PFH/pf_harness_args.py" ] && [ -f "$PFH/screen_lean.sh" ] || fail 2 "PREREAD=1 but the pf tools / screen_lean.sh are missing in $PFH"
  fi
  for a in $(echo "$ARMS" | tr ',' ' '); do : > "$R/trn-logs/1600-$a.log"; done      # the arms' logs are appended to by every start: begin empty
  $PY tools/pancake/spec_lint.py --dir bench/specs --quiet > "$R/$LABEL.lint.txt" 2>&1 || true
  [ "${TRN_DRYONLY:-}" = 1 ] && { echo "TRN_DRYONLY ok: $LABEL spec copied, no engine started"; exit 0; }
  if [ $LEAN = 1 ]; then
    set +u; . "$PFH/screen_lean.sh"; SL_RESULTS=$R; export SL_RESULTS; screen_lean "$LABEL" 1600-trn-screen 1000 trn-iq2xs "${TRN_SCREEN_TIMEOUT:-4200}"; rc=$?; set -u
  else
  timeout -k 100 "${TRN_SCREEN_TIMEOUT:-4200}" $PY tools/pancake/abtest.py bench/specs/1600-trn-screen.json --tier screen --regime-all --regime-prefill-min 1000 --regime-retries 2 --regime-pause 10 --out "$R/$LABEL.jsonl" > "$R/$LABEL.stdout" 2>&1
  rc=$?
  echo "SCREEN_DONE rc=$rc prefill-min=1000" >> "$R/$LABEL.stdout"
  fi
  echo $rc > "$R/$LABEL.rc"
  sha1sum "$EXE" >> "$R/$LABEL.exe.sha1" 2>&1
  $PY "$HERE/trn_summary.py" screen "$R" "$LABEL" iq2xs "$ARMS" "$R/$LABEL.stdout" > "$R/$LABEL.sumout" 2>&1
  [ $LEAN = 1 ] && [ -s "$R/$LABEL.pfverdict.txt" ] && { echo "---- LEAN VERDICT (pf_verdict.py, pack trn-iq2xs; arm vs ref only: tailNr vs tailN is read from the table above) ----" >> "$R/$LABEL-summary.txt"; cat "$R/$LABEL.pfverdict.txt" >> "$R/$LABEL-summary.txt"; }
  grep -q "PROOF PROBLEM" "$R/$LABEL-summary.txt" 2>/dev/null && PROOF=PROBLEM || PROOF=ok
  echo "TRN_DONE $LABEL rc=$rc proof=$PROOF arms=$ARMS$([ $LEAN = 1 ] && echo " lean=${LEAN_BLOCK:-screen1}")" >> "$R/$LABEL.stdout"
  exit $rc
fi
# ---- gates: the spec cut (same-binary rule, arm env = arm name), logs per stage label
O=$R/$LABEL; mkdir -p "$O" || exit 1
$PY "$HERE/trn_spec.py" cut "$HERE/trn-gate-spec.json" "$O/spec.json" "$ARMS" "$R/trn-gates" "$LABEL" "$EXE" > "$R/$LABEL.spec.txt" 2>&1 || { cat "$R/$LABEL.spec.txt"; fail 2 "spec cut failed"; }
SPEC=$O/spec.json
for a in $(echo "$ARMS" | tr ',' ' '); do : > "$R/trn-gates/engine-$LABEL-$a.log"; done
if [ "$W" = qg ]; then
  [ -f "$SETV2" ] || fail 2 "missing $SETV2"
  $PY tools/pancake/quality_gate.py "$SPEC" --out "$O" --set "$SETV2" --dry-run > "$R/$LABEL.dry.txt" 2>&1 || { cat "$R/$LABEL.dry.txt"; fail 2 "gate dry run failed"; }
  [ "${TRN_DRYONLY:-}" = 1 ] && { echo "TRN_DRYONLY ok: $LABEL plan check passed, no engine started"; tail -12 "$R/$LABEL.dry.txt"; exit 0; }
  timeout -k 100 "${TRN_QG_TIMEOUT:-9000}" $PY tools/pancake/quality_gate.py "$SPEC" --out "$O" --set "$SETV2" --near-tie > "$R/$LABEL.stdout" 2>&1
  rc=$?
  echo $rc > "$R/$LABEL.rc"
  for a in $(echo "$ARMS" | tr ',' ' '); do [ "$a" = ref ] && continue; [ -f "$O/$a.verdict.txt" ] && cp "$O/$a.verdict.txt" "$R/$LABEL-$a.verdict.txt"; done
  sha1sum "$EXE" >> "$R/$LABEL.exe.sha1" 2>&1
  $PY "$HERE/trn_summary.py" qg "$O" "$R" "$LABEL" iq2xs "$ARMS" >> "$R/$LABEL.stdout" 2>&1
  grep -q "PROOF PROBLEM" "$R/$LABEL-summary.txt" 2>/dev/null && PROOF=PROBLEM || PROOF=ok
  echo "TRN_DONE $LABEL rc=$rc proof=$PROOF mode=fixed arms=$ARMS" >> "$R/$LABEL.stdout"
  exit $rc
fi
if [ "$W" = tgh ]; then TASKS=$TASKS_HIST; XTRA="--limit ${TRN_TG_LIMIT:-100} --tasks-only"; REPS=${TRN_TG_REPS:-3}; TMO=${TRN_TGH_TIMEOUT:-18000}
else TASKS=$TASKS_DEFAULT; XTRA=""; REPS=${TRN_TG_REPS:-5}; TMO=${TRN_TG_TIMEOUT:-12000}; fi
[ -f "$TASKS" ] || fail 2 "missing task set $TASKS"
# shellcheck disable=SC2086
$PY tools/pancake/task_gate.py "$SPEC" --tasks "$TASKS" --reps $REPS $XTRA --no-base-repeat --dry-run > "$R/$LABEL.dry.txt" 2>&1 || { cat "$R/$LABEL.dry.txt"; fail 2 "task gate dry run failed"; }
[ "${TRN_DRYONLY:-}" = 1 ] && { echo "TRN_DRYONLY ok: $LABEL plan check passed, no server started"; tail -12 "$R/$LABEL.dry.txt"; exit 0; }
# shellcheck disable=SC2086
timeout -k 100 "$TMO" $PY tools/pancake/task_gate.py "$SPEC" --out "$O/run" --tasks "$TASKS" --reps $REPS $XTRA --no-base-repeat > "$R/$LABEL.stdout" 2>&1
rc=$?
echo $rc > "$R/$LABEL.rc"
[ -f "$O/run/REPORT.txt" ] && cp "$O/run/REPORT.txt" "$R/$LABEL-report.txt"
sha1sum "$EXE" >> "$R/$LABEL.exe.sha1" 2>&1
$PY "$HERE/trn_summary.py" tg "$O/run" "$R" "$LABEL" iq2xs "$ARMS" "$LABEL" >> "$R/$LABEL.stdout" 2>&1
grep -q "PROOF PROBLEM" "$R/$LABEL-summary.txt" 2>/dev/null && PROOF=PROBLEM || PROOF=ok
echo "TRN_DONE $LABEL rc=$rc proof=$PROOF set=$W arms=$ARMS" >> "$R/$LABEL.stdout"
exit $rc
