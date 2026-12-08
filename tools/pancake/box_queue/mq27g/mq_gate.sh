#!/bin/sh
# mq_gate.sh STAGE [--check]   the two e2e screens of the MQ27 package (branch port/v0227-mmq).  Box-queue agent 2026-12-06.  Gate words live only in this file, never in a stage line.
# NOTE: this file lives in its OWN directory mq27g/ (nb102m/rd_patch_m.py copies the directory of the script it runs and follows its $D/ references: next to mq_prep.sh it would pull in bq27/ and the 1000-file old build dir).
#   mqs1950  spec 1950-mq27-w11-screen   build-mq27w-102  arms q36-def / q36-w11 (STRATA_Q36_FUSED_W11=1)       cases short / long32k / long64k   regime floor 400   ESTIMATE ~35 min, cap 90
#   mqs1951  spec 1951-mq27-mmq-oracle   build-mq27-102   arms mmq15 / nommq15 (STRATA_Q36_NO_MMQ=1) / mmq15-dense (STRATA_DENSE_MMQ=1)   same cases     regime floor 400   ESTIMATE ~50 min, cap 120
#   KILL rule of 1951 (owner): MMQ < +10% e2e prefill at 32K over its own NO_MMQ arm = do NOT restore MMQ into dev (T-1942 stays).  Spec 1952 (confirm) is HELD: not here.
# Guards (rc 2 refused / rc 3 busy or disk, nothing started): binary, env file, model on the NVMe (not a symlink), spec in the tree, q36 preset, disk floor 25 GiB, no process named strata,
#   engine-read env check (every STRATA_Q36_* / STRATA_DENSE_* name an arm sets must be a string of the binary, else the arm is INERT) -> rc 2.
# After the run: per-START proof check of the spec's proof regexes against results/STAGE/<arm>-r*-a*.engine.log (an arm start missing a regex = INERT; a log showing a switch line of ANOTHER arm = CONTAMINATED): rc 7 AFTER the data is kept.
# Run it through the ROCm 10.2 shim copy:  RD_STAGE=NAME RD_LABEL=NAME sh $D/nb102m/rd_run.sh build-mq27w-102|build-mq27-102 sh $D/mq27g/mq_gate.sh NAME
# Last line: MQG_DONE stage=NAME rc=N proof=ok|PROBLEM|NONE exe=same|CHANGED.
set -u
D=/home/dan/clone-of-d/pancake-box/leads-test
R=$D/results
STAGE=${1:-}; MODE=${2:-}
fail() { echo "MQG_DONE stage=$STAGE rc=$2 proof=n/a ($1)"; exit "$2"; }
Q36=/home/dan/clone-of-d/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
case "$STAGE" in
  mqs1950) SPECN=1950-mq27-w11-screen; BT=mq27w-102; FLOOR=400; CAP=5400;;
  mqs1951) SPECN=1951-mq27-mmq-oracle; BT=mq27-102;  FLOOR=400; CAP=7200;;
  *) echo "usage: $0 mqs1950|mqs1951 [--check]"; exit 2;;
esac
EXE=$D/build-$BT/strata; ENVF=$D/env-$BT.sh
[ -x "$EXE" ] || fail "missing executable $EXE" 2
[ -f "$ENVF" ] || fail "missing env file $ENVF (mq_prep.sh)" 2
[ -f "$Q36" ] || fail "missing model $Q36" 2
[ -L "$Q36" ] && fail "model $Q36 is a symlink (parked?): the stage needs it on the NVMe" 2
FREE_GB=$(df -P /home/dan/clone-of-d 2>/dev/null | awk 'NR==2 {print int($4/1048576)}')
[ "${FREE_GB:-0}" -ge 25 ] || fail "free disk ${FREE_GB:-?} GB below the 25 GB floor" 3
if [ "$STAGE" = mqs1950 ]; then   # THE GATE of the own route: stage mqpar (wmma vs dp4a bit-identical + reference check) must have ended rc 0, else the route is killed and the screen is not run
  [ "$(cat "$R/mqpar.rc" 2>/dev/null)" = 0 ] || fail "results/mqpar.rc is not 0 (parity gate failed or stage not run): the W11 route is killed, no screen" 2
fi
[ -e "$R/$STAGE.jsonl" ] && fail "$R/$STAGE.jsonl exists: never overwritten" 2
[ -e "$R/$STAGE" ] && fail "$R/$STAGE exists: never overwritten" 2
if pgrep -x strata > /dev/null 2>&1; then fail "a process named strata is running: the box is not idle" 3; fi
set +u; . "$ENVF" || exit 1; set -u      # cd to the mq27 worktree, ABTEST_PYTHON, the ROCm 10.2 environment
PY=${ABTEST_PYTHON:-python3}
SPEC=bench/specs/$SPECN.json
[ -f "$SPEC" ] || fail "missing $SPEC in $(pwd)" 2
[ -f configs/pancake/qwen36-ud-q4_k_xl-q36-box.json ] || fail "missing the q36 preset in $(pwd)/configs/pancake" 2
for v in $("$PY" -I -c 'import json,sys;s=json.load(open(sys.argv[1]));print(" ".join(sorted({k for a in s["arms"].values() for k in a["env"] if k.startswith(("STRATA_Q36_","STRATA_DENSE_"))})))' "$SPEC"); do
  grep -a -c "$v" "$EXE" > /dev/null 2>&1 || fail "the engine binary does not contain the name $v: an arm setting it would be INERT" 2
done
for arm in $("$PY" -I -c 'import json,sys;print(" ".join(json.load(open(sys.argv[1]))["arms"]))' "$SPEC"); do
  e=$("$PY" -I -c 'import json,sys;print(json.load(open(sys.argv[1]))["arms"][sys.argv[2]]["exe"])' "$SPEC" "$arm"); [ "$e" = "$EXE" ] || fail "arm $arm names exe $e, not $EXE" 2
done
echo "MQG stage=$STAGE spec=$SPECN floor=$FLOOR cap=$CAP exe=$EXE sha1=$(sha1sum "$EXE" | cut -d' ' -f1) dir=$(pwd)"
[ "$MODE" = "--check" ] && { echo "MQG_DONE stage=$STAGE rc=0 proof=n/a (check only, nothing started)"; exit 0; }
SHA0=$(sha1sum "$EXE" | cut -d' ' -f1)
SOFT=$((CAP - 1200)); export ABTEST_SOFT_STOP_S=$SOFT
timeout -k 100 "$CAP" "$PY" tools/pancake/abtest.py "$SPEC" --tier screen --regime-all --regime-prefill-min "$FLOOR" --regime-retries 2 --regime-pause 10 --out "$R/$STAGE.jsonl" > "$R/$STAGE.stdout" 2>&1
RC=$?
echo "SCREEN_DONE rc=$RC prefill-min=$FLOOR cap=$CAP soft-stop=$SOFT" >> "$R/$STAGE.stdout"
tail -12 "$R/$STAGE.stdout" | cut -c1-220
LOGDIR=$R/$STAGE; [ -d "$LOGDIR" ] || LOGDIR=$R/$STAGE.d
"$PY" -I - "$SPEC" "$LOGDIR" > "$R/$STAGE.proof.txt" 2>&1 <<'PYEOF'
import glob, json, re, sys
spec = json.load(open(sys.argv[1])); logdir = sys.argv[2]
proof = spec.get("proof") or {}
SW = re.compile(r"FUSED_W11|on MMQ|dense MMQ")
bad = 0
for arm, pats in proof.items():
    logs = sorted(glob.glob("%s/%s-r*-a*.engine.log" % (logdir, arm)))
    if not logs:
        print("MQ_PROOF %s: NO engine log under %s (the arm never started?)" % (arm, logdir)); bad += 1; continue
    forb = sorted({p for a2, ps in proof.items() if a2 != arm for p in ps if SW.search(p) and p not in pats})
    for lg in logs:
        t = open(lg, errors="replace").read()
        miss = [p for p in pats if not re.search(p, t)]
        cont = [p for p in forb if re.search(p, t)]
        st = "ok" if not miss and not cont else ("INERT" if miss else "CONTAMINATED")
        if st != "ok": bad += 1
        print("MQ_PROOF %s %s: %s%s%s" % (arm, lg.rsplit("/", 1)[-1], st, (" missing=%r" % miss) if miss else "", (" foreign=%r" % cont) if cont else ""))
print("MQ_PROOF_SUMMARY bad_starts=%d" % bad)
sys.exit(7 if bad else 0)
PYEOF
PRC=$?
cat "$R/$STAGE.proof.txt" | tail -25 | cut -c1-260
PROOF=ok; [ "$PRC" = 0 ] || PROOF=PROBLEM
SHA1=$(sha1sum "$EXE" | cut -d' ' -f1)
[ "$SHA0" = "$SHA1" ] || echo "MQG WARNING: the executable changed during the run"
echo "$RC" > "$R/$STAGE.rc"
[ "$RC" = 0 ] && [ "$PROOF" = PROBLEM ] && RC=7
echo "MQG_DONE stage=$STAGE rc=$RC proof=$PROOF exe=$([ "$SHA0" = "$SHA1" ] && echo same || echo CHANGED)"
exit "$RC"
