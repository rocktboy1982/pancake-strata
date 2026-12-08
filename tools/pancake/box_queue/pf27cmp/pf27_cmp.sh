#!/bin/sh
# pf27cmp COPY (2026-12-07, box-queue repair agent) of pf27/pf27_cmp.sh for the stages pf27cmpo2 / pf27cmpq2.  The stage lines of pf27cmpo / pf27cmpq were REFUSED by rd_patch (script dir -> the ft helper dir under hl -> a doc line naming the hl queue helper -> the whole hl dir, 2000+ files).  Own small dir; refcache.py + bs_store.py copied into ft/ (no reference into hl).  Behaviour, arms, specs, build and proof identical to the failed stages.
# pf27_cmp.sh STAGE [--check]  |  pf27_cmp.sh --postcheck STAGE
#   ONE-RUN comparison stages (owner 2026-12-06: "Why are the winner tests so long? 1 run and a comparison should work, not a 7 h test").  PC-written, not run when written.
#   pf27cmpo  spec 1916  Ornith: arms orn-pfg, orn-rq-fa (candidates, first) and orn-def (last, or from the reference cache)     ESTIMATE ~28 min (serve ~19 + KL ~9), caps 50 + 30 min
#   pf27cmpq  spec 1917  Qwen3.6 UD-Q4_K_XL: arms q36-fa (first) and q36-def                                                      ESTIMATE ~13 min (serve ~8 + KL ~5), caps 30 + 20 min
#   Replaces the held stages pf27cfo / pf27klo / pf27cfq / pf27tgo / pf27tgq (pf27_gate.sh is untouched and still runs them if they are re-queued).
# Steps (each has its own cap; a later step runs even when an earlier one failed, the rc says which):
#   1. pf_cmp.py serve    ONE engine start per arm, the same fixed request set to every arm (long16k, 24 repo-history prompts, long32k), proof per start on the log it wrote
#   2. pf_kl.py           teacher-forced KL / top-1 at 4096 tokens, one run per arm (def + the candidates), raw numbers
#   3. pf_cmp.py verdict  the comparison + the written verdict (results/STAGE-report.txt, results/STAGE.d/verdict.txt)
# Files of the stage (all under results/): STAGE.stdout (everything), STAGE.d/ (per-arm *.cmp.json, *.engine.log of the used starts, kl*, verdict.*), STAGE-report.txt, STAGE.rc, STAGE.proof.txt.
# Last line: PF27C_DONE stage=NAME rc=N proof=ok|PROBLEM.   rc 2 refused (nothing started), 3 disk floor / box busy, 7 proof problem (INERT / CONTAMINATED start; data kept), 124 a cap, otherwise the step rc.
# Run it through the ROCm 10.2 redirect shim:  RD_STAGE=NAME RD_LABEL=NAME sh $D/nb102x/rd_run.sh build-pf27-102 sh $D/pf27cmp/pf27_cmp.sh NAME
set -u
D=/home/dan/clone-of-d/pancake-box/leads-test
PFH=$D/pf27cmp
R=$D/results
STAGE=${1:-}; MODE=${2:-}
usage() { echo "usage: $0 pf27cmpo|pf27cmpq|pf27cmpo2|pf27cmpq2 [--check] | --postcheck STAGE"; exit 2; }
fail() { echo "PF27C_DONE stage=$STAGE rc=$2 proof=n/a ($1)"; exit "$2"; }
ORN=/home/dan/clone-of-d/Strata-data/models-new/ornith-Q4_K_M/Ornith-1.5-35B-Q4_K_M.gguf
Q36=/home/dan/clone-of-d/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
EXE=$D/build-pf27-102/strata
ENVF=$D/env-pf27-102.sh
TASKS=$D/gates-iq3s/repo-history.json
if [ "$STAGE" = "--postcheck" ]; then
  # read-only re-check of a finished stage: the per-start proof of every USED engine log in results/NAME.d (the files the run itself wrote)
  PCS=${2:-}; [ -n "$PCS" ] || usage
  case "$PCS" in pf27cmpo|pf27cmpo2) PCSPEC=1916-pf27-cmp-ornith;; pf27cmpq|pf27cmpq2) PCSPEC=1917-pf27-cmp-q36;; *) usage;; esac
  PCD=$R/$PCS.d; [ -d "$PCD" ] || { echo "no $PCD"; exit 2; }
  PCARMS=$(ls "$PCD" | sed -n 's/^\(.*\)-r0-a[0-9]*\.engine\.log$/\1/p' | sort -u | tr '\n' ' ')
  [ -n "$PCARMS" ] || { echo "no engine logs under $PCD"; exit 2; }
  # shellcheck disable=SC2086
  python3 "$PFH/pf_proof.py" "$PFH/specs/$PCSPEC.json" --glob-dir "$PCD" $PCARMS; exit $?
fi
KLARMS=""; SPECN=""; MODEL=""; GGUF=""; CAPS=0; CAPK=0
case "$STAGE" in
  pf27cmpo|pf27cmpo2) SPECN=1916-pf27-cmp-ornith; MODEL=orn; GGUF=$ORN; KLARMS=def,pfg,rq-fa; CAPS=3000; CAPK=1800;;
  pf27cmpq|pf27cmpq2) SPECN=1917-pf27-cmp-q36;    MODEL=q36; GGUF=$Q36; KLARMS=def,fa;        CAPS=1800; CAPK=1200;;
  *) usage;;
esac
SPEC=$PFH/specs/$SPECN.json
# ---- guards (rc 2 / 3 = nothing started)
[ -x "$EXE" ] || fail "missing executable $EXE" 2
[ -f "$ENVF" ] || fail "missing env file $ENVF" 2
[ -f "$GGUF" ] || fail "missing model $GGUF" 2
[ -L "$GGUF" ] && fail "model $GGUF is a symlink (parked on another disk?): the stage needs it on the NVMe" 2
FREE_GB=$(df -P /home/dan/clone-of-d 2>/dev/null | awk 'NR==2 {print int($4/1048576)}')
[ "${FREE_GB:-0}" -ge 25 ] || fail "free disk ${FREE_GB:-?} GB below the 25 GB floor" 3
for f in pf_cmp.py pf_kl.py pf_proof.py; do [ -f "$PFH/$f" ] || fail "missing $PFH/$f" 2; done
[ -f "$SPEC" ] || fail "missing $SPEC" 2
[ -f "$TASKS" ] || fail "missing the history prompt set $TASKS" 2
[ -f "$PFH/ft/refcache.py" ] || fail "missing $PFH/ft/refcache.py" 2
[ -f "$D/q36kv/q36kv_gate.py" ] || fail "missing $D/q36kv/q36kv_gate.py (imported by pf_kl.py and pf_cmp.py verdict)" 2
[ -e "$R/$STAGE.d" ] && fail "$R/$STAGE.d exists: never overwritten" 2
[ -e "$R/$STAGE.rc" ] && fail "$R/$STAGE.rc exists: never overwritten" 2
set +u; . "$ENVF" || exit 1; set -u      # cd to the pf27 worktree, ABTEST_PYTHON, the ROCm 10.2 environment
PY=${ABTEST_PYTHON:-python3}
"$PY" -c "import numpy, regex" 2>/dev/null || fail "python $PY has no numpy / regex (the KL probe needs both)" 2
[ -d bench/corpus/src ] || fail "missing the haystack corpus $(pwd)/bench/corpus/src" 2
[ -f tools/pancake/abtest.py ] || fail "missing the harness in $(pwd)/tools/pancake" 2
grep -q "def rocm_root_for_config" tools/pancake/abtest.py || fail "the harness in $(pwd) lacks the ROCm 10.2 root patch" 2
[ -f configs/pancake/qwen36-ud-q4_k_xl-q36-box.json ] || fail "missing the q36 preset in $(pwd)/configs/pancake" 2
# every ENV an arm sets must be read by the engine: grep the binary (the names are strings in the executable)
for v in $("$PY" -I -c 'import json,sys;s=json.load(open(sys.argv[1]));print(" ".join(sorted({k for a in s["arms"].values() for k in a["env"] if k.startswith("STRATA_Q36_")})))' "$SPEC"); do
  grep -a -c "$v" "$EXE" > /dev/null 2>&1 || fail "the engine binary does not contain the name $v: an arm setting it would be INERT" 2
done
echo "PF27C stage=$STAGE spec=$SPECN exe=$EXE sha1=$(sha1sum "$EXE" | cut -d' ' -f1) dir=$(pwd) caps=$CAPS+$CAPK"
if [ "$MODE" = "--check" ]; then
  "$PY" "$PFH/pf_cmp.py" plan --spec "$SPEC" --repo "$(pwd)" --tasks "$TASKS" --out "${TMPDIR:-/tmp}/pf27c-plan-$STAGE" --refcache-root "$R/refcache" --ft-dir "$PFH/ft" || fail "plan failed" 2
  echo "PF27C_DONE stage=$STAGE rc=0 proof=n/a (check only, nothing started)"; exit 0
fi
# a foreign engine on the box makes every number wrong
if pgrep -x strata > /dev/null 2>&1; then fail "a process named strata is running: the box is not idle" 3; fi
SHA0=$(sha1sum "$EXE" | cut -d' ' -f1)
mkdir -p "$R/$STAGE.d" "$R/refcache" || fail "cannot create $R/$STAGE.d" 2
RC=0; PROOF=ok
# ---- 1. serve: one engine start per arm + the request set + proof per start (written by the run itself, on the logs it used)
timeout -k 100 "$CAPS" "$PY" "$PFH/pf_cmp.py" serve --spec "$SPEC" --repo "$(pwd)" --tasks "$TASKS" --out "$R/$STAGE.d" --refcache-root "$R/refcache" --ft-dir "$PFH/ft" --port 8080 > "$R/$STAGE.stdout" 2>&1
SRC=$?
echo "SERVE_DONE rc=$SRC cap=$CAPS" >> "$R/$STAGE.stdout"
# ---- 2. teacher-forced KL / top-1 at 4096 tokens, one run per arm (def + candidates)
export Q36KV_EXE=$EXE
timeout -k 100 "$CAPK" "$PY" "$PFH/pf_kl.py" --model "$MODEL" --gguf "$GGUF" --corpus "$(pwd)/bench/corpus/src" --tools-dir "$(pwd)/terminal/tools" --q36kv-dir "$D/q36kv" \
  --out "$R/$STAGE.d" --name "$STAGE" --exe "$EXE" --lens 4096 --steps 64 --arms "$KLARMS" >> "$R/$STAGE.stdout" 2>&1
KRC=$?
echo "KL_DONE rc=$KRC cap=$CAPK" >> "$R/$STAGE.stdout"
# ---- 3. the comparison + the verdict (runs even when a step failed: it prints what is missing)
"$PY" "$PFH/pf_cmp.py" verdict --spec "$SPEC" --out "$R/$STAGE.d" --name "$STAGE" --kl "$R/$STAGE.d/$STAGE.kl.json" --kl-len 4096 --gguf "$GGUF" \
  --tools-dir "$(pwd)/terminal/tools" --q36kv-dir "$D/q36kv" > "$R/$STAGE-report.txt" 2>&1
VRC=$?
cat "$R/$STAGE-report.txt" >> "$R/$STAGE.stdout"
# the proof file = the per-start check on the used logs (the files this stage wrote: results/STAGE.d/ARM-r0-aN.engine.log); the serve step already did it per arm, this is the same check in one place
sh "$PFH/pf27_cmp.sh" --postcheck "$STAGE" > "$R/$STAGE.proof.txt" 2>&1
PRC=$?
[ "$SRC" = 7 ] && PRC=7
[ "$KRC" = 7 ] && PRC=7
[ "$PRC" = 0 ] && PROOF=ok || PROOF=PROBLEM
tail -12 "$R/$STAGE.proof.txt"
grep -a -A6 "== FINAL" "$R/$STAGE-report.txt" | head -12
SHA1=$(sha1sum "$EXE" | cut -d' ' -f1)
[ "$SHA0" = "$SHA1" ] || echo "PF27C WARNING: the executable changed during the run"
# rc: a cap or a failed step wins; 7 (proof) only when everything else is 0
RC=0
for x in "$SRC" "$KRC" "$VRC"; do [ "$x" = 0 ] || [ "$x" = 7 ] || { RC=$x; break; }; done
[ "$RC" = 0 ] && [ "$PROOF" = PROBLEM ] && RC=7
echo "$RC" > "$R/$STAGE.rc"
echo "PF27C_DONE stage=$STAGE rc=$RC proof=$PROOF serve=$SRC kl=$KRC verdict=$VRC exe=$([ "$SHA0" = "$SHA1" ] && echo same || echo CHANGED)"
exit "$RC"
