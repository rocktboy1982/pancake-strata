#!/bin/sh
# ftval_run.sh [--check]     stage ftval1  (DRIVER VALIDATION)     PC-written 2026-12-06, NOT RUN on the box.  Gate words live only in this file, never in a stage line.
# Purpose (owner click 2026-12-06): prove that the fast-start driver copy (tools/pancake/abtest_ft.py with --early-abort-load 0.8 --no-warmup-arm) gives the SAME verdicts as the old
#   driver on an EXISTING finished screen: the spec of ft-iq2-l1 (Flash-Next IQ2_XS, 6 arms, old result 12.9 min, binary c542b266...) is run again into the NEW label ftval1.
# Derived from ft/ft_run.sh (lean copy pattern of hl/ftq36b/ft_run.sh); the live files are never edited.  Differences: fixed slice iq2-l1, the spec is the OLD spec file COPIED (arm log paths
#   re-pointed to results/ftval1-logs/ so the old engine logs are never appended to), the driver file is abtest_ft.py with the two new flags, ft_sum gets a private log dir, and at the end
#   dv_compare.py compares old vs new and prints ONE line  DRIVER_VALIDATION verdicts=SAME|DIFF starts old/new minutes old/new.
# Run through the redirect shim:  RD_STAGE=ftval1 RD_LABEL=ftval1 sh $D/nb102/rd_run.sh build-dev27-102 sh $D/hl/ftval/ftval_run.sh
# Guards (rc 2/3, nothing started): nbmake-dev27-102.rc 0, binary sha1 == the sha1 the OLD run recorded (a rebuilt binary would confound the comparison), driver copy present and equal to the
#   PC package sha1, old result files present, no ftval1 result yet, disk floor 25 GiB, box not busy, IQ2_XS shard 1 a real file on the NVMe, spec rules (ROCm 10.2 only, exe, tuning file),
#   engine-read env check (every arm switch name is a literal inside the binary), proof regexes compile AND match the old engine log of the arm, spec_lint, harness argument check.
# --check: all guards + preflight on a temp copy, writes nothing under results/ or the tool tree, starts nothing.
# Overrides (stub tests ONLY): FV_D FV_NB FV_PY FV_EXE FV_TREE FV_CAP_S FV_NOGATE FV_DRVSHA.
set -u
FV_D=${FV_D:-/home/dan/clone-of-d/pancake-box/leads-test}
NB_D=${NB_D:-$FV_D}; export NB_D
. "${FV_NB:-$FV_D/nb}/nb_common.sh"          # D N R NR say finish free_gib need_floor busy
STAGE=ftval1; RCNAME=ftval1
OLDL=ft-iq2-l1; NEWL=ftval1
CHECK=0; [ "${1:-}" = "--check" ] && CHECK=1
if [ $CHECK = 1 ]; then      # --check writes nothing under results/: no stage log, no rc file
  say() { echo "$(date '+%F %T') $*"; }
  finish() { say "CHECK_DONE rc=$1"; exit "$1"; }
fi
PY=${FV_PY:-python3}; CAPS=${FV_CAP_S:-1800}
TREE=${FV_TREE:-$D/dev27wt}; ENVF=$D/env-dev27-102.sh
EXE=${FV_EXE:-$D/build-dev27-102/strata}
DRV=$TREE/tools/pancake/abtest_ft.py
LIVE=$TREE/tools/pancake/abtest      # the live (old) driver, never edited; written without its .py so the queue preflight does not mistake the sha1 lines for harness calls
DRVSHA=${FV_DRVSHA:-6d01196803d81fb9085da45739b468b2734b3682}
HL=$D/hl/ftval; PFH=$D/pf; FT=$D/ft
OLDSPEC=$R/ft-spec/$OLDL.json
T0=$(date +%s)
if [ "${FV_NOGATE:-0}" != 1 ]; then
  [ "$(cat "$R/nbmake-dev27-102.rc" 2>/dev/null)" = 0 ] || { say "ERROR results/nbmake-dev27-102.rc is not 0: the build is not USABLE"; finish 2; }
fi
[ -x "$EXE" ] || { say "ERROR binary $EXE missing"; finish 2; }
[ -f "$DRV" ] || { say "ERROR driver copy $DRV missing (install_ft.sh --install)"; finish 2; }
[ "$(sha1sum "$DRV" | cut -d' ' -f1)" = "$DRVSHA" ] || { say "ERROR driver copy sha1 is not the package sha1 $DRVSHA: refusing (it is not the file that was reviewed)"; finish 2; }
case "$(sha1sum "$LIVE.py" | cut -d' ' -f1)" in d418f1e14b98*) ;; *) say "WARN the live driver sha1 is not d418f1e1...: the OLD result may come from another driver version";; esac
for f in jsonl stdout sum.json summary.txt exe.sha1; do [ -s "$R/$OLDL.$f" ] || { say "ERROR old result file $R/$OLDL.$f missing"; finish 2; }; done
[ -s "$OLDSPEC" ] || { say "ERROR old spec $OLDSPEC missing"; finish 2; }
OLDSHA=$(head -1 "$R/$OLDL.exe.sha1" | cut -d' ' -f1); NOWSHA=$(sha1sum "$EXE" | cut -d' ' -f1)
[ "$OLDSHA" = "$NOWSHA" ] || { say "ERROR binary sha1 $NOWSHA differs from the one of the old run $OLDSHA: the comparison would be confounded"; finish 2; }
[ ! -e "$R/$NEWL.jsonl" ] && [ ! -e "$R/$NEWL.stdout" ] && [ ! -e "$R/$NEWL.sum.json" ] && [ ! -d "$R/$NEWL-logs" ] || { say "ERROR a $NEWL result already exists (never overwritten: move it away by hand)"; finish 2; }
need_floor "${FV_NVME:-/home/dan/clone-of-d}"
[ $CHECK = 1 ] || { busy && { say "ERROR box busy (a foreign measured job): refusing to start"; finish 3; }; }
s1=$(ls "${FV_DATA:-/home/dan/clone-of-d/Strata-data}"/models/IQ2_XS/*-00001-of-00002.gguf 2>/dev/null | head -1)
[ -n "$s1" ] && [ ! -L "$s1" ] || { say "ERROR IQ2_XS shard 1 missing or parked (symlink)"; finish 2; }
[ "$(df --output=source "$s1" | tail -1)" = "$(df --output=source /home/dan/clone-of-d | tail -1)" ] || say "WARN the IQ2_XS pack is not on the NVMe of /home/dan/clone-of-d"
[ -f "$TREE/configs/pancake/flashnext-iq2_xs-v0223-stock-hip.json" ] || { say "ERROR base preset missing in $TREE"; finish 2; }
# ---- spec copy (arm logs re-pointed) + ROCm 10.2 rules + engine-read env + proof regexes vs the old engine logs
WORK=$(mktemp -d "${TMPDIR:-/tmp}/ftval.XXXXXX") || { say "ERROR mktemp"; finish 2; }
SPEC=$WORK/$NEWL.json
"$PY" -I - "$OLDSPEC" "$SPEC" "$R/$NEWL-logs" "$EXE" "$R/ft-logs" "$OLDL" <<'PYEOF' || { say "ERROR spec copy / rules failed (see above)"; rm -rf "$WORK"; finish 2; }
import json, os, re, sys
src, dst, logdir, exe, oldlogs, oldlab = sys.argv[1:7]
txt = open(src).read()
s = json.loads(txt)
bad = []
if "core-10.0" in txt:
    bad.append("the spec names /opt/rocm/core-10.0")
for name, a in s["arms"].items():
    e = a.get("env", {})
    if a.get("exe") != exe:
        bad.append("arm %s exe %s is not %s" % (name, a.get("exe"), exe))
    if e.get("STRATA_ROCM_ROOT") != "/opt/rocm/core-10.2" or e.get("ROCM_PATH") != "/opt/rocm/core-10.2":
        bad.append("arm %s lacks the ROCm 10.2 roots" % name)
    t = e.get("STRATA_HIPBLASLT_TUNING")
    if t and not os.path.exists(t):
        bad.append("arm %s tuning file %s missing" % (name, t))
    a.setdefault("config", {})["log"] = os.path.join(logdir, name + ".log")
# engine-read env: the switch names that differ from base must be literals of the binary (an inert arm is not a result)
base = s["arms"]["base"].get("env", {})
data = open(exe, "rb").read()
for name, a in s["arms"].items():
    for k, v in a.get("env", {}).items():
        if k.startswith("STRATA_") and base.get(k) != v and k.encode() not in data:
            bad.append("arm %s switch %s is not read by the engine binary (inert arm)" % (name, k))
# proof regexes: compile and match the OLD engine log of the arm
for name, rxs in (s.get("proof") or {}).items():
    p = os.path.join(oldlogs, "%s-%s.log" % (oldlab.replace("ft-", ""), name))
    try:
        t = open(p, encoding="utf-8", errors="replace").read()
    except OSError:
        if name != "base-late":   # the closing base keeps its engine log in the work dir only (ft_sum does not judge it)
            bad.append("old engine log %s missing (proof regexes of %s cannot be tested)" % (p, name))
        continue
    for rx in rxs:
        try:
            if not re.search(rx, t):
                bad.append("proof regex of %s does not match its old engine log: %s" % (name, rx[:60]))
        except re.error as ex:
            bad.append("proof regex of %s does not compile: %s" % (name, ex))
if bad:
    print("PREFLIGHT FAIL:\n  " + "\n  ".join(bad))
    sys.exit(1)
json.dump(s, open(dst, "w"), indent=1)
print("preflight spec ok: %d arms (%s), logs -> %s" % (len(s["arms"]), ",".join(s["arms"]), logdir))
PYEOF
mkdir -p "$WORK/lint"; cp "$SPEC" "$WORK/lint/"
"$PY" "$TREE/tools/pancake/spec_lint.py" --dir "$WORK/lint" > "$WORK/lint.log" 2>&1 || { say "ERROR spec_lint found a phantom arm reference: $(head -3 "$WORK/lint.log")"; rm -rf "$WORK"; finish 2; }
set +u; [ -f "$ENVF" ] && . "$ENVF"; set -u          # cd dev27wt, ROCm 10.2 on LD_LIBRARY_PATH, ABTEST_PYTHON ...
case "${LD_LIBRARY_PATH:-}" in *core-10.2*) ;; *) [ "${FV_NOGATE:-0}" = 1 ] || { say "ERROR LD_LIBRARY_PATH after $ENVF has no /opt/rocm/core-10.2"; rm -rf "$WORK"; finish 2; };; esac
case "${LD_LIBRARY_PATH:-}" in *core-10.0*) say "ERROR LD_LIBRARY_PATH names /opt/rocm/core-10.0"; rm -rf "$WORK"; finish 2;; esac
PY=${ABTEST_PYTHON:-$PY}
cd "$TREE" || { say "ERROR no tree $TREE"; rm -rf "$WORK"; finish 2; }
# regime canary floor: same rule as ft_run.sh (the spec has no prefill case -> 0 = off)
HASPF=$("$PY" -I -c 'import json,sys;s=json.load(open(sys.argv[1]));print(1 if any(c.startswith("long") and not c.startswith("longdec") for c in s["cases"]) else 0)' "$SPEC")
if [ "$HASPF" = 0 ]; then PMIN=0; else PMIN=1000; fi
say "regime canary floor PMIN=$PMIN (spec has a prefill case: $HASPF)"
TAIL="--tier screen --reps 1 --no-early-stop --regime-all --regime-prefill-min $PMIN --regime-retries 2 --regime-pause 10"
NEWF="--early-abort-load 0.8 --no-warmup-arm"
# the driver argument check uses the driver's OWN parser (pf_harness_args.py reads the source of the file it is given)
# (the new flags read os.environ inside the parser section, which the checker's namespace lacks: the names are injected as builtins for this one call, nothing is edited)
if [ -f "$PFH/pf_harness_args.py" ]; then
  "$PY" -I -c 'import builtins, os, sys, runpy; builtins.os = os; builtins.sys = sys; f = sys.argv[1]; sys.argv = sys.argv[1:]; runpy.run_path(f, run_name="__main__")' "$PFH/pf_harness_args.py" --abtest "$DRV" -- bench/specs/$NEWL.json $TAIL $NEWF --out "$R/$NEWL.jsonl" > "$WORK/args.out" 2>&1; arc=$?
  if [ $arc != 0 ]; then say "ERROR the driver rejects the arguments (rc $arc): $(head -3 "$WORK/args.out")"; rm -rf "$WORK"; finish 2; fi
  say "driver argument check: $(head -1 "$WORK/args.out" | cut -c1-200)"
fi
CMD="$PY tools/pancake/abtest_ft.py bench/specs/$NEWL.json $TAIL $NEWF --out $R/$NEWL.jsonl"
if [ $CHECK = 1 ]; then say "check ok ftval1: $CMD"; echo "FTVAL_CHECK ok"; rm -rf "$WORK"; exit 0; fi
# ---- run (nothing below runs in --check)
mkdir -p "$R/$NEWL-logs" "$R/ft-spec" || { say "ERROR mkdir"; rm -rf "$WORK"; finish 2; }
cp "$SPEC" "$R/ft-spec/$NEWL.json" && cp "$SPEC" "bench/specs/$NEWL.json" || { say "ERROR cannot copy the spec"; rm -rf "$WORK"; finish 2; }
STOPF=$NR/$STAGE.sampler.stop; rm -f "$STOPF"
FT_EXE=$EXE FT_OUT=$R/$NEWL.environ FT_STOP=$STOPF sh "$FT/ft_envsample.sh" > /dev/null 2>&1 &
SAMP=$!
sha1sum "$EXE" > "$R/$NEWL.exe.sha1" 2>&1
sha1sum "$DRV" "$LIVE.py" > "$R/$NEWL.driver.sha1" 2>&1
TD0=$(date +%s)
timeout -k 60 "$CAPS" $CMD > "$R/$NEWL.stdout" 2>&1; rc=$?
TD1=$(date +%s)
: > "$STOPF"; sleep 1; wait "$SAMP" 2>/dev/null
echo $rc > "$R/$NEWL.rc.run"; say "driver rc=$rc (124 = the cap of $CAPS s cut the run: read what ran)"
sha1sum "$EXE" >> "$R/$NEWL.exe.sha1" 2>&1
[ "$(cut -d' ' -f1 "$R/$NEWL.exe.sha1" | sort | uniq -c | awk '$1!=2' | wc -l | tr -d ' ')" = 0 ] || say "WARN the binary changed during the run"
grep -a -i -E "verdict|PROMOTE|MUDDY|DRIFT|PROOF PROBLEM|INERT|EARLY-ABORT|EARLY-REDO|REGIME-PAUSE|no-warmup-arm" "$R/$NEWL.stdout" | tail -14 | tee -a "$NR/$STAGE.log"
"$PY" -I "$FT/ft_sum.py" "$SPEC" "$R/$NEWL.jsonl" --env-samples "$R/$NEWL.environ" --logs "$R/$NEWL-logs" --out-json "$R/$NEWL.sum.json" > "$R/$NEWL.summary.txt" 2>&1
tail -22 "$R/$NEWL.summary.txt" | tee -a "$NR/$STAGE.log"
# ---- comparison (old minutes: run.log of the old stage; new: this stage's wall clock so far)
NEWMIN=$(awk -v a="$T0" -v b="$(date +%s)" 'BEGIN{printf "%.1f", (b-a)/60}')
NEWDRV=$(awk -v a="$TD0" -v b="$TD1" 'BEGIN{printf "%.1f", (b-a)/60}')
OM=$("$PY" -I - "$D/run.log" nbft-iq2-l1 "$R/$OLDL.stdout" "$R/$OLDL.jsonl" <<'PYEOF'
import datetime as dt, json, re, sys
rl, st, so, sj = sys.argv[1:5]
P = lambda x: dt.datetime.strptime(x, "%Y-%m-%d %H:%M:%S")
start = end = None
for l in open(rl, errors="replace"):
    m = re.match(r"^(\S+ \S+) (START|END) %s( rc=(\d+))?" % re.escape(st), l)
    if not m:
        continue
    if m[2] == "START":
        start = P(m[1])
    elif m[4] == "0" and start:
        end = P(m[1]); break
stage = (end - start).total_seconds() / 60 if start and end else None
t0 = None
for l in open(so, errors="replace"):
    m = re.match(r"^STARTDIAG (\S+)T(\S+) ", l)
    if m:
        t0 = P(m[1] + " " + m[2]); break
last = None
for l in open(sj):
    if l.strip():
        last = P(json.loads(l)["t"])
drv = (last - t0).total_seconds() / 60 if t0 and last else None
print("%s %s" % ("%.1f" % stage if stage is not None else "?", "%.1f" % drv if drv is not None else "?"))
PYEOF
)
OLDMIN=${OM%% *}; OLDDRV=${OM##* }
"$PY" -I "$HL/dv_compare.py" --old "$R/$OLDL" --new "$R/$NEWL" --old-min "$OLDMIN" --new-min "$NEWMIN" --old-drv-min "$OLDDRV" --new-drv-min "$NEWDRV" --out "$R/$NEWL.dv.txt" 2>&1 | tee -a "$NR/$STAGE.log" | tail -30
grep -a '^DRIVER_VALIDATION' "$R/$NEWL.dv.txt" 2>/dev/null | tee -a "$NR/$STAGE.log" || say "DRIVER_VALIDATION line missing (comparator failed)"
rm -rf "$WORK"
finish $rc
