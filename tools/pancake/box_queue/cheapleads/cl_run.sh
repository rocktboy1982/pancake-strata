#!/bin/sh
# cl_run.sh MODE [--check]   (stage cl-MODE) - the CHEAP-LEADS stages.  PC-written 2026-12-04, NOT RUN, NOT queued.  Gate words live only in this file, never in a stage line.
#   SCREEN modes (short, one binary build-dm, n small, <= 45 min each):
#     adapt-scr   spec 1510  AF4 STRATA_ADAPT_MID (ref, mid0, mid1, nd-ref, nd-mid1, ref-late) + the '#4870 mid-coverage' log check          est 13-20 min (dmscreen MEASURED 19 min for 10 starts incl. one redo: ~1.9 min/start; 7 starts)
#     hsa-scr     spec 1511  AF9 GPU_MAX_HW_QUEUES=7, HSA_NO_SCRATCH_RECLAIM=1, HSA_SCRATCH_SINGLE_LIMIT                                    est 11-17 min (6 starts)
#     pass-scr    cl_pass.py AF1 pass-size KL probe, 7 engine starts, small set (CL_BUDGET tokens, default 8000)                              est 22-40 min (7 starts: loads ~1.5-2 min each + scoring; 1-token windows ~16 ms/token is a source comment, not measured)
#     health-scr  spec 1512  AF11 per-start decode health: CL_REPS (default 8) independent engine starts of one config                        est 13-22 min (8 starts)
#   CONFIRM / GATE modes (longer; run only after the screen of the same lead says go; same binary, same stack):
#     adapt-cnf   spec 1510 confirm tier, CL_REPS (3) starts per arm in A B B A rounds, arms CL_ARMS (default ref,mid1,nd-ref,nd-mid1,ref-late: NO warmup arm, the confirm tier runs every arm once per round)   est 28-40 min (15 starts)
#     hsa-cnf     spec 1511 confirm tier, CL_REPS (3) starts per arm, arms CL_ARMS (default ref,hwq7,noreclaim,scratchlim,ref-late)                              est 28-40 min (15 starts)
#     pass-cnf    cl_pass.py, bigger set (CL_BUDGET default 16000), same 7 starts                                                             est 30-55 min
#     health-cnf  spec 1512, CL_REPS (default 16) starts                                                                                       est 27-40 min (16 starts)
# ONE binary per stage: $D/build-dm/strata (dm-policy 0b30ede83; STRATA_ADAPT_MID is in it: grep of the binary shows the string and the log line).
# Results: $D/results/cl-MODE.{jsonl,stdout,rc,exe.sha1}, cl-MODE-summary.txt, per-start engine logs $D/results/cl-MODE/<arm>-r<rep>-a<attempt>.engine.log; pass modes: $D/results/cl-MODE/<arm>.tsv + report.
# Never overwrites: refuses (rc 2) when the result file already has content.  Disk: no copy; engine spill <= 2 GiB; floor CL_FLOOR_GIB (25).
# --check: the guards, the spec cut and the command line are printed; nothing is started.
# Overrides (stage-line prefix): CL_REPS CL_ARMS CL_BUDGET CL_TIMEOUT CL_PMIN CL_ENVFILE CL_RESULTS CL_W CL_NVME CL_EXE
set -u
CL_HERE=$(cd "$(dirname "$0")" && pwd)
MODE=${1:-}
case "$MODE" in adapt-scr|adapt-cnf|hsa-scr|hsa-cnf|pass-scr|pass-cnf|health-scr|health-cnf) ;; *) echo "usage: cl_run.sh adapt-scr|adapt-cnf|hsa-scr|hsa-cnf|pass-scr|pass-cnf|health-scr|health-cnf [--check]"; exit 2;; esac
CHECK=0; [ "${2:-}" = "--check" ] && CHECK=1
[ -f "${CL_ENVFILE:-/home/dan/clone-of-d/pancake-box/leads-test/env-p24.sh}" ] || { echo "no env file"; exit 2; }
set +u; . "${CL_ENVFILE:-/home/dan/clone-of-d/pancake-box/leads-test/env-p24.sh}" || exit 1; set -u   # D, ABTEST_PYTHON, rocm env (cd p24wt)
R=${CL_RESULTS:-$D/results}; W=${CL_W:-$D/cheapleads}; NVME=${CL_NVME:-/home/dan/clone-of-d}
EXE=${CL_EXE:-$D/build-dm/strata}; FLOOR=${CL_FLOOR_GIB:-25}; PMIN=${CL_PMIN:-1000}
LABEL=cl-$MODE; WORK=$R/$LABEL
PY=${ABTEST_PYTHON:-python3}
mkdir -p "$R" 2>/dev/null
fail() { echo "ERROR $LABEL: $2" > "$R/$LABEL.stdout"; echo "$1" > "$R/$LABEL.rc"; echo "$LABEL DONE rc=$1: $2"; exit "$1"; }
free_gib() { df -BG --output=avail "$1" 2>/dev/null | tail -1 | tr -dc 0-9; }
[ -x "$EXE" ] || fail 2 "missing executable $EXE (stage dmmake)"
grep -qx 0 "$R/dmmake.rc" 2>/dev/null || fail 2 "results/dmmake.rc is not 0"
[ -d "$D/dmwt/tools/pancake" ] && [ -f "$D/dmwt/tools/pancake/abtest.py" ] && [ -f "$D/dmwt/terminal/tools/force_check.py" ] || fail 2 "no dmwt tool tree"
[ -f "$D/dmwt/configs/pancake/flashnext-iq2_xs-v0223-stock-hip.json" ] || fail 2 "no base preset in dmwt"
for f in cl_sum.py cl_cut.py cl_pass.py cl_mkset.py 1510-cl-adapt-mid.json 1511-cl-hsa-env.json 1512-cl-health.json cl-pass-spec.json; do [ -f "$W/$f" ] || fail 2 "missing $W/$f"; done
f=$(free_gib "$NVME"); [ "${f:-0}" -ge "$FLOOR" ] || fail 3 "free space ${f:-?} GiB on $NVME < $FLOOR GiB floor"
if [ "$CHECK" = 0 ] && [ -s "$R/$LABEL.jsonl" -o -s "$R/$LABEL-summary.txt" -o -d "$WORK" ]; then fail 2 "$LABEL results already exist (never overwritten: move them away by hand)"; fi
cd "$D/dmwt" || exit 1
CL_MINPCT=${CL_MINPCT:-}; SPECN=""; TIER=screen; REPS=1; TMO=${CL_TIMEOUT:-2700}; ARMS=""; BUDGET=8000; KIND=abtest
case "$MODE" in
  adapt-scr)  SPECN=1510-cl-adapt-mid ;;
  hsa-scr)    SPECN=1511-cl-hsa-env ;;
  adapt-cnf)  SPECN=1510-cl-adapt-mid; CL_MINPCT=${CL_MINPCT:-3}; TIER=confirm; REPS=${CL_REPS:-3}; TMO=${CL_TIMEOUT:-4200}; ARMS=${CL_ARMS:-ref,mid1,nd-ref,nd-mid1,ref-late} ;;
  hsa-cnf)    SPECN=1511-cl-hsa-env; CL_MINPCT=${CL_MINPCT:-3}; TIER=confirm; REPS=${CL_REPS:-3}; TMO=${CL_TIMEOUT:-4200}; ARMS=${CL_ARMS:-ref,hwq7,noreclaim,scratchlim,ref-late} ;;
  health-scr) SPECN=1512-cl-health; TIER=health; REPS=${CL_REPS:-8}; TMO=${CL_TIMEOUT:-3000} ;;
  health-cnf) SPECN=1512-cl-health; TIER=health; REPS=${CL_REPS:-16}; TMO=${CL_TIMEOUT:-4200} ;;
  pass-scr)   KIND=pass; BUDGET=${CL_BUDGET:-8000}; TMO=${CL_TIMEOUT:-2700} ;;
  pass-cnf)   KIND=pass; BUDGET=${CL_BUDGET:-16000}; TMO=${CL_TIMEOUT:-3600} ;;
esac
if [ "$KIND" = abtest ]; then
  if [ -n "$ARMS" ]; then
    $PY "$W/cl_cut.py" "$W/$SPECN.json" "bench/specs/$SPECN.json" "$ARMS" || fail 2 "spec cut failed"
  else
    cp "$W/$SPECN.json" "bench/specs/$SPECN.json" || fail 2 "cannot copy the spec into $(pwd)/bench/specs"
  fi
  $PY - "bench/specs/$SPECN.json" "$EXE" <<'PYEOF' || fail 2 "spec check failed (exe of an arm != $EXE)"
import json, sys
s = json.load(open(sys.argv[1]))
for n, a in s["arms"].items():
    assert a["exe"] == sys.argv[2], (n, a["exe"])
    assert a["env"].get("STRATA_ADAPT_KMISS") == "2,4", n
print("spec ok: arms", ",".join(s["arms"]), "exe", sys.argv[2])
PYEOF
  OUTJ=$R/$LABEL.jsonl
  case "$TIER" in
    screen)  CMD="$PY tools/pancake/abtest.py bench/specs/$SPECN.json --tier screen --regime-all --regime-prefill-min $PMIN --regime-retries 2 --regime-pause 10 --out $OUTJ" ;;
    confirm) CMD="$PY tools/pancake/abtest.py bench/specs/$SPECN.json --tier confirm --reps $REPS --block 0 --outlier robust --reclaim-max 3 --no-early-stop --regime-all --regime-prefill-min $PMIN --regime-retries 2 --regime-pause 10 --out $OUTJ" ;;
    health)  CMD="$PY tools/pancake/abtest.py bench/specs/$SPECN.json --tier confirm --reps $REPS --block 0 --outlier robust --reclaim-max 3 --no-early-stop --regime-all --regime-prefill-min 1 --regime-retries 0 --regime-pause 10 --out $OUTJ" ;;
  esac
else
  SET=$R/$LABEL.set.json
  CMD="$PY $W/cl_pass.py run $W/cl-pass-spec.json $SET $WORK"
fi
if [ "$CHECK" = 1 ]; then
  if [ "$KIND" = pass ]; then
    $PY "$W/cl_mkset.py" "$D/p24wt/bench/quality/set-v2.json" "${TMPDIR:-/tmp}/$LABEL.check.set.json" --budget "$BUDGET" || fail 2 "set build failed"
    $PY "$W/cl_pass.py" run "$W/cl-pass-spec.json" "${TMPDIR:-/tmp}/$LABEL.check.set.json" "${TMPDIR:-/tmp}/$LABEL.check.out" --dry-run || fail 2 "pass probe dry run failed"
  fi
  echo "check ok ($LABEL). command: $CMD"; exit 0
fi
sha1sum "$EXE" > "$R/$LABEL.exe.sha1" 2>&1
if [ "$KIND" = abtest ]; then
  timeout -k 100 "$TMO" $CMD > "$R/$LABEL.stdout" 2>&1
  rc=$?
  echo $rc > "$R/$LABEL.rc"
  sha1sum "$EXE" >> "$R/$LABEL.exe.sha1" 2>&1
  if [ "$TIER" = health ]; then
    $PY "$W/cl_sum.py" health "$OUTJ" "$WORK" "$R/$LABEL-summary.txt" >> "$R/$LABEL.stdout" 2>&1
    PROOF=ok; grep -q "VOID" "$R/$LABEL-summary.txt" 2>/dev/null && PROOF=PROBLEM; [ -s "$R/$LABEL-summary.txt" ] || PROOF=PROBLEM
  else
    $PY "$W/cl_sum.py" screen "bench/specs/$SPECN.json" "$OUTJ" "$WORK" "$R/$LABEL-summary.txt" $CL_MINPCT >> "$R/$LABEL.stdout" 2>&1
    PROOF=ok; grep -q "PROOF PROBLEM" "$R/$LABEL-summary.txt" 2>/dev/null && PROOF=PROBLEM; [ -s "$R/$LABEL-summary.txt" ] || PROOF=PROBLEM
  fi
else
  mkdir -p "$WORK"
  $PY "$W/cl_mkset.py" "$D/p24wt/bench/quality/set-v2.json" "$SET" --budget "$BUDGET" > "$R/$LABEL.stdout" 2>&1 || fail 2 "set build failed"
  timeout -k 100 "$TMO" $CMD >> "$R/$LABEL.stdout" 2>&1
  rc=$?
  echo $rc > "$R/$LABEL.rc"
  sha1sum "$EXE" >> "$R/$LABEL.exe.sha1" 2>&1
  $PY "$W/cl_pass.py" report "$WORK" "$R/$LABEL-summary.txt" >> "$R/$LABEL.stdout" 2>&1
  PROOF=ok; [ -s "$WORK/W1.tsv" ] || PROOF=PROBLEM
fi
echo "CL_DONE $LABEL rc=$rc proof=$PROOF" >> "$R/$LABEL.stdout"
exit $rc
