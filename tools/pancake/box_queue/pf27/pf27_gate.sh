#!/bin/sh
# pf27_gate.sh STAGE [--check]  - confirm + quality stages of the PREFILL switches (owner click 2026-12-06 'Confirm (n=3) + KL/task quality gate'; branch port/v0227-prefill).  PC-written, not run when written.
#   Gate words live only in this file, never in a stage line.
#   pf27cfo   spec 1913  Ornith confirm A: orn-def / orn-pfg / orn-rq-fa, short + long32k, confirm tier, 3 starts per arm, A B B A        regime floor 40    ESTIMATE ~50 min, cap 120
#   pf27cf64  spec 1914  Ornith confirm B: orn-pfg / orn-rq-fa, long64k (the default arm is NOT run at 64K: 15 min per read)             regime floor 200   ESTIMATE ~26 min, cap 60
#   pf27cfq   spec 1915  Qwen3.6 FA stack confirm: q36-def / q36-fa, short + long32k + long64k, 3 starts per arm                         regime floor 400   ESTIMATE ~30 min, cap 60
#   pf27klo   pf_kl.py   Ornith teacher-forced KL / top-1 at 4096 + 16000 tokens: def, def-b (floor), pfg, rq, rq-fa    RAW numbers only         ESTIMATE ~35 min, cap 120
#   pf27klq   pf_kl.py   Qwen3.6 teacher-forced KL / top-1 at 4096 + 16000 tokens: def, def-b (floor), fa              RAW numbers only         ESTIMATE ~15 min, cap 60
#   pf27tgo   task gate  Ornith, history set (100 tasks x 3 reps, tasks only), arms of spec 1913: def / pfg / rq-fa (no base repeat)                         ESTIMATE ~100-130 min, cap 240
#   pf27tgq   task gate  Qwen3.6, history set, arms of spec 1915: def / fa                                                                                 ESTIMATE ~40-50 min, cap 150
# Each stage: guards (rc 2 / 3, nothing started: binary, model on the NVMe and not a symlink, disk floor 25 GB, spec / script copies, no old result) -> the run -> the per-START proof check
#   (pf_proof.py: an arm whose proof regex counts 0 in a start's engine log = INERT, an arm showing another arm's switch line = CONTAMINATED: rc 7 AFTER the data is kept).
# Last line: PF27G_DONE stage=NAME rc=N proof=ok|PROBLEM|n/a.   rc 2 refused, 3 disk floor / busy, 7 proof problem, 124 the cap, otherwise the run rc.
# Modes besides --check: `--postcheck DIR SPEC ARM...` (read-only: runs only the per-start proof check on an existing results dir; used to test the check on a finished run).
# Run it through the ROCm 10.2 redirect shim:  RD_STAGE=NAME RD_LABEL=NAME sh $D/nb102x/rd_run.sh build-pf27-102 sh $D/pf27/pf27_gate.sh NAME
set -u
D=/home/dan/clone-of-d/pancake-box/leads-test
PFH=$D/pf27
R=$D/results
STAGE=${1:-}; MODE=${2:-}
usage() { echo "usage: $0 pf27cfo|pf27cf64|pf27cfq|pf27klo|pf27klq|pf27tgo|pf27tgq [--check] | --postcheck DIR SPEC ARM..."; exit 2; }
fail() { echo "PF27G_DONE stage=$STAGE rc=$2 proof=n/a ($1)"; exit "$2"; }
ORN=/home/dan/clone-of-d/Strata-data/models-new/ornith-Q4_K_M/Ornith-1.5-35B-Q4_K_M.gguf
Q36=/home/dan/clone-of-d/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
EXE=$D/build-pf27-102/strata
ENVF=$D/env-pf27-102.sh
if [ "$STAGE" = "--postcheck" ]; then
  [ $# -ge 4 ] || usage
  PCDIR=$2; PCSPEC=$3; shift 3
  python3 "$PFH/pf_proof.py" "$PCSPEC" --glob-dir "$PCDIR" "$@"; exit $?
fi
KIND=""; SPECN=""; FLOOR=0; CAP=0; MODEL=""; ARMS=""; GGUF=""
case "$STAGE" in
  pf27cfo)  KIND=confirm; SPECN=1913-pf27-ornith-confirm-32k; FLOOR=40;  CAP=7200;  MODEL=orn; ARMS="orn-def orn-pfg orn-rq-fa"; GGUF=$ORN;;
  pf27cf64) KIND=confirm; SPECN=1914-pf27-ornith-confirm-64k; FLOOR=200; CAP=3600;  MODEL=orn; ARMS="orn-pfg orn-rq-fa"; GGUF=$ORN;;
  pf27cfq)  KIND=confirm; SPECN=1915-pf27-q36-fa-confirm;     FLOOR=400; CAP=3600;  MODEL=q36; ARMS="q36-def q36-fa"; GGUF=$Q36;;
  pf27klo)  KIND=kl;      MODEL=orn; CAP=7200;  GGUF=$ORN;;
  pf27klq)  KIND=kl;      MODEL=q36; CAP=3600;  GGUF=$Q36;;
  pf27tgo)  KIND=tg; SPECN=1913-pf27-ornith-confirm-32k; MODEL=orn; CAP=14400; ARMS="orn-def orn-pfg orn-rq-fa"; GGUF=$ORN;;
  pf27tgq)  KIND=tg; SPECN=1915-pf27-q36-fa-confirm;     MODEL=q36; CAP=9000;  ARMS="q36-def q36-fa"; GGUF=$Q36;;
  *) usage;;
esac
# ---- guards (nothing started below this block fails silently)
[ -x "$EXE" ] || fail "missing executable $EXE" 2
[ -f "$ENVF" ] || fail "missing env file $ENVF" 2
[ -f "$GGUF" ] || fail "missing model $GGUF" 2
[ -L "$GGUF" ] && fail "model $GGUF is a symlink (parked on another disk?): the stage needs it on the NVMe" 2
FREE_GB=$(df -P /home/dan/clone-of-d 2>/dev/null | awk 'NR==2 {print int($4/1048576)}')
[ "${FREE_GB:-0}" -ge 25 ] || fail "free disk ${FREE_GB:-?} GB below the 25 GB floor" 3
for f in pf_proof.py pf_kl.py; do [ -f "$PFH/$f" ] || fail "missing $PFH/$f" 2; done
[ "$KIND" = kl ] || [ -f "$PFH/specs/$SPECN.json" ] || fail "missing $PFH/specs/$SPECN.json" 2
if [ "$KIND" = confirm ] || [ "$KIND" = tg ]; then
  [ "$KIND" = tg ] && { [ -f "$D/gates-iq3s/repo-history.json" ] || fail "missing the history task set $D/gates-iq3s/repo-history.json" 2; }
fi
[ -e "$R/$STAGE.jsonl" ] && fail "$R/$STAGE.jsonl exists: never overwritten" 2
[ -e "$R/$STAGE.d" ] && fail "$R/$STAGE.d exists: never overwritten" 2
set +u; . "$ENVF" || exit 1; set -u      # cd to the pf27 worktree, ABTEST_PYTHON, the ROCm 10.2 environment
PY=${ABTEST_PYTHON:-python3}
case "$KIND" in
  confirm|tg)
    if [ -f "bench/specs/$SPECN.json" ]; then
      cmp -s "bench/specs/$SPECN.json" "$PFH/specs/$SPECN.json" || fail "bench/specs/$SPECN.json in $(pwd) differs from $PFH/specs/$SPECN.json (never overwritten: move it away by hand)" 2
    else
      cp "$PFH/specs/$SPECN.json" "bench/specs/$SPECN.json" || fail "cannot copy the spec into $(pwd)/bench/specs" 2
    fi
    [ -f configs/pancake/qwen36-ud-q4_k_xl-q36-box.json ] || fail "missing the q36 preset in $(pwd)/configs/pancake" 2
    # every ENV an arm sets must be read by the engine: grep the binary (strings are in the executable)
    for v in $("$PY" -I -c 'import json,sys;s=json.load(open(sys.argv[1]));print(" ".join(sorted({k for a in s["arms"].values() for k in a["env"] if k.startswith("STRATA_Q36_")})))' "bench/specs/$SPECN.json"); do
      grep -a -c "$v" "$EXE" > /dev/null 2>&1 || fail "the engine binary does not contain the name $v: an arm setting it would be INERT" 2
    done;;
  kl)
    "$PY" -c "import numpy, regex" 2>/dev/null || fail "python $PY has no numpy / regex (the KL probe needs both)" 2
    [ -f "$D/q36kv/q36kv_gate.py" ] || fail "missing $D/q36kv/q36kv_gate.py (imported by pf_kl.py)" 2
    [ -d bench/corpus/src ] || fail "missing the haystack corpus $(pwd)/bench/corpus/src" 2
    for v in STRATA_Q36_PF_GROUPED STRATA_Q36_REQUANT_DOWN STRATA_Q36_FA STRATA_Q36_ATT_GROUPED STRATA_Q36_FA_HEAVY_FIRST; do
      grep -a -c "$v" "$EXE" > /dev/null 2>&1 || fail "the engine binary does not contain the name $v: an arm setting it would be INERT" 2
    done;;
esac
echo "PF27G stage=$STAGE kind=$KIND spec=${SPECN:-none} floor=$FLOOR cap=$CAP exe=$EXE sha1=$(sha1sum "$EXE" | cut -d' ' -f1) dir=$(pwd)"
[ "$MODE" = "--check" ] && { echo "PF27G_DONE stage=$STAGE rc=0 proof=n/a (check only, nothing started)"; exit 0; }
# a foreign engine on the box makes every number wrong (the confirm harness has its own busy gate and returns rc 3; the others are checked here)
if [ "$KIND" != confirm ] && pgrep -x strata > /dev/null 2>&1; then fail "a process named strata is running: the box is not idle" 3; fi
SHA0=$(sha1sum "$EXE" | cut -d' ' -f1)
mkdir -p "$R/$STAGE.d" || fail "cannot create $R/$STAGE.d" 2
PROOF=n/a; RC=0
case "$KIND" in
  confirm)
    SOFT=$((CAP - 1500)); export ABTEST_SOFT_STOP_S=$SOFT         # no NEW engine start after cap - 25 min (a started arm finishes its reads)
    timeout -k 100 "$CAP" "$PY" tools/pancake/abtest.py "bench/specs/$SPECN.json" --tier confirm --reps 3 --no-early-stop --regime-all --regime-prefill-min "$FLOOR" \
      --regime-retries 1 --regime-pause 10 --retries 1 --out "$R/$STAGE.jsonl" > "$R/$STAGE.stdout" 2>&1
    RC=$?
    echo "CONFIRM_DONE rc=$RC prefill-min=$FLOOR soft-stop=$SOFT cap=$CAP" >> "$R/$STAGE.stdout"
    # the harness wrote the per-start engine logs next to its jsonl: results/STAGE/<arm>-r<rep>-a<attempt>.engine.log
    LOGDIR=$R/$STAGE
    [ -d "$LOGDIR" ] || LOGDIR=$R/$STAGE.d
    # shellcheck disable=SC2086
    "$PY" "$PFH/pf_proof.py" "bench/specs/$SPECN.json" --glob-dir "$LOGDIR" $ARMS > "$R/$STAGE.proof.txt" 2>&1
    PRC=$?;;
  kl)
    export Q36KV_EXE=$EXE
    timeout -k 100 "$CAP" "$PY" "$PFH/pf_kl.py" --model "$MODEL" --gguf "$GGUF" --corpus "$D/pf27wt/bench/corpus/src" --tools-dir "$D/pf27wt/terminal/tools" \
      --q36kv-dir "$D/q36kv" --out "$R/$STAGE.d" --name "$STAGE" --exe "$EXE" --lens 4096,16000 --steps 64 > "$R/$STAGE.stdout" 2>&1
    RC=$?
    PRC=0; [ "$RC" = 7 ] && PRC=7;;       # pf_kl.py returns 7 itself for INERT / CONTAMINATED rows (data kept)
  tg)
    # the gate spec = the confirm spec's arms, one fresh engine log per arm (config.log), no warmup arm (the first arm is the base)
    GS=$R/$STAGE.d/gate-spec.json
    "$PY" -I - "bench/specs/$SPECN.json" "$GS" "$R/$STAGE.d" <<'PYEOF' || fail "gate spec cut failed" 2
import json, sys
s = json.load(open(sys.argv[1]))
for n, a in s["arms"].items():
    a.setdefault("config", {})["log"] = "%s/engine-%s.log" % (sys.argv[3], n)
json.dump(s, open(sys.argv[2], "w"), indent=1)
PYEOF
    TASKS=$D/gates-iq3s/repo-history.json
    "$PY" tools/pancake/task_gate.py "$GS" --tasks "$TASKS" --reps 3 --limit 100 --tasks-only --no-base-repeat --dry-run > "$R/$STAGE.dry.txt" 2>&1 || { cat "$R/$STAGE.dry.txt"; fail "task gate dry run failed (see $R/$STAGE.dry.txt)" 2; }
    timeout -k 100 "$CAP" "$PY" tools/pancake/task_gate.py "$GS" --out "$R/$STAGE.d/run" --tasks "$TASKS" --reps 3 --limit 100 --tasks-only --no-base-repeat > "$R/$STAGE.stdout" 2>&1
    RC=$?
    [ -f "$R/$STAGE.d/run/REPORT.txt" ] && cp "$R/$STAGE.d/run/REPORT.txt" "$R/$STAGE-report.txt"
    PRC=0
    for arm in $ARMS; do
      lg=$R/$STAGE.d/engine-$arm.log
      if [ -s "$lg" ]; then "$PY" "$PFH/pf_proof.py" "bench/specs/$SPECN.json" "$arm" "$lg" >> "$R/$STAGE.proof.txt" 2>&1 || PRC=7
      else echo "PF_PROOF $arm: no engine log $lg (the arm never started?)" >> "$R/$STAGE.proof.txt"; PRC=7; fi
    done;;
esac
[ "${PRC:-0}" = 0 ] && PROOF=ok || PROOF=PROBLEM
cat "$R/$STAGE.proof.txt" 2>/dev/null | tail -20
SHA1=$(sha1sum "$EXE" | cut -d' ' -f1)
[ "$SHA0" = "$SHA1" ] || echo "PF27G WARNING: the executable changed during the run"
echo "$RC" > "$R/$STAGE.rc"
# the run rc wins unless it is 0 and the proof check found a problem (7: INERT / CONTAMINATED: the data stays in $R/$STAGE*, read it, do not rerun)
[ "$RC" = 0 ] && [ "$PROOF" = PROBLEM ] && RC=7
echo "PF27G_DONE stage=$STAGE rc=$RC proof=$PROOF exe=$([ "$SHA0" = "$SHA1" ] && echo same || echo CHANGED)"
exit "$RC"
