#!/bin/sh
# ftval4_run.sh [--check]     stage ftval4  (SHORT DRIVER RE-VALIDATION)     PC-written 2026-12-07, NOT RUN on the box.  Gate words live only in this file, never in a stage line.
# Why: ftval4 (2026-12-07, DRIVER_VALIDATION2 INCONCLUSIVE-REGIME) showed that KEEPING a slow anchor start made ecap-ref MUDDY (edit +13.6) while the same-session stock driver, which re-runs slow
#      starts, got PROMOTE (+36.4).  OWNER ORDER 2026-12-07 'redo slow anchor starts': abtest_ft3.py = the driver with the redo-anchor policy (ft_abort_rule3.py = tools/pancake/dg/ft_abort_rule.py):
#      a slow ANCHOR/BASE start is redone up to 2 times in the same run (NOT-MEASURED, never START-FAILED), a non-anchor start once; all tries slow = the last is kept, flagged SLOW-KEPT = INCONCLUSIVE-REGIME;
#      run budget 8 aborts / 900 s of discarded loads (worst case 8 x ~110 s = 880 s).
# What (anchor + base + base-late only, same cases and binary sha as the old screen ft-iq2-l1, old result 2026-12-05):
#   part 1  the NEW driver (tools/pancake/abtest_ft3.py: --early-abort-load 0.8 --no-warmup-arm --early-anchor ecap-ref, redo policy defaults) on spec arms warmup,base,ecap-ref,base-late -> results/ftval4.*
#   part 2  the STOCK driver on the same spec in the SAME session -> results/ftval4c.*  (the CONTROL: same box state, it re-runs slow starts like the new policy)
#   judge   ft_dv2.py judge: acceptance = anchor PROMOTE with edit gain > +20%, no verdict flip vs the stored old run, 0 start-failed, every arm >= 1 record, minutes <= the CONTROL's minutes +10%,
#           and no slow-kept anchor/base record (verdict ACCEPT / REJECT / INCONCLUSIVE-BOX / INCONCLUSIVE-REGIME).
# Run through the redirect shim:  RD_STAGE=ftval4 RD_LABEL=ftval4 sh $D/nb102/rd_run.sh build-dev27-102 sh $D/ftval4/ftval4_run.sh     (own small dir: rd_patch copies the script's directory)
# Guards (rc 2/3, nothing started): build usable, binary sha1 == the sha1 the OLD run recorded, both driver files present with the reviewed sha1, ft_dv2.py present, old result files present,
#   no ftval4 result yet, disk floor, box not busy, IQ2_XS shard 1 a real file on the NVMe, spec rules (ROCm 10.2 only, exe, tuning file), engine-read env check, proof regexes match the old
#   engine logs, spec_lint, harness argument check of BOTH drivers.
# --check: all guards + preflight on a temp copy, writes nothing under results/ or the tool tree, starts nothing.
# Overrides (stub tests ONLY): FV_D FV_NB FV_PY FV_EXE FV_TREE FV_CAP_S FV_CAP_C FV_NOGATE FV_DRVSHA FV_RULESHA.
set -u
FV_D=${FV_D:-/home/dan/clone-of-d/pancake-box/leads-test}
NB_D=${NB_D:-$FV_D}; export NB_D
. "${FV_NB:-$FV_D/nb}/nb_common.sh"          # D N R NR say finish free_gib need_floor busy
STAGE=ftval4; RCNAME=ftval4
OLDL=ft-iq2-l1; NEWL=ftval4; CTLL=ftval4c
ARMS=warmup,base,ecap-ref,base-late
CHECK=0; [ "${1:-}" = "--check" ] && CHECK=1
if [ $CHECK = 1 ]; then      # --check writes nothing under results/: no stage log, no rc file
  say() { echo "$(date '+%F %T') $*"; }
  finish() { say "CHECK_DONE rc=$1"; exit "$1"; }
fi
PY=${FV_PY:-python3}; CAPS=${FV_CAP_S:-1200}; CAPC=${FV_CAP_C:-780}
TREE=${FV_TREE:-$D/dev27wt}; ENVF=$D/env-dev27-102.sh
EXE=${FV_EXE:-$D/build-dev27-102/strata}
DRV=$TREE/tools/pancake/abtest_ft3.py
RULEF=$TREE/tools/pancake/ft_abort_rule3.py
LIVE=$TREE/tools/pancake/abtest      # the stock driver, never edited; written without its .py so the queue preflight does not mistake the sha1 lines for harness calls
DRVSHA=${FV_DRVSHA:-f5e3bce9d5ece08b4a75e3480ea7173ef356310c}
RULESHA=${FV_RULESHA:-aaf6673cc5093e508d64c5fb576b750604234fd7}
HL=$D/ftval4; PFH=$D/pf; FT=$D/ft
DV=$HL/ft_dv2.py
OLDSPEC=$R/ft-spec/$OLDL.json
T0=$(date +%s)
if [ "${FV_NOGATE:-0}" != 1 ]; then
  [ "$(cat "$R/nbmake-dev27-102.rc" 2>/dev/null)" = 0 ] || { say "ERROR results/nbmake-dev27-102.rc is not 0: the build is not USABLE"; finish 2; }
fi
[ -x "$EXE" ] || { say "ERROR binary $EXE missing"; finish 2; }
[ -f "$DRV" ] || { say "ERROR driver copy $DRV missing (scp it from the PC package first)"; finish 2; }
[ -f "$RULEF" ] || { say "ERROR $RULEF missing"; finish 2; }
[ -f "$DV" ] || { say "ERROR $DV missing"; finish 2; }
[ "$(sha1sum "$DRV" | cut -d' ' -f1)" = "$DRVSHA" ] || { say "ERROR driver copy sha1 is not the package sha1 $DRVSHA: refusing (it is not the file that was reviewed)"; finish 2; }
[ "$(sha1sum "$RULEF" | cut -d' ' -f1)" = "$RULESHA" ] || { say "ERROR ft_abort_rule.py sha1 is not the package sha1 $RULESHA: refusing"; finish 2; }
case "$(sha1sum "$LIVE.py" | cut -d' ' -f1)" in d418f1e14b98*) ;; *) say "WARN the stock driver sha1 is not d418f1e1...: the OLD result may come from another driver version";; esac
for f in jsonl stdout sum.json summary.txt exe.sha1; do [ -s "$R/$OLDL.$f" ] || { say "ERROR old result file $R/$OLDL.$f missing"; finish 2; }; done
[ -s "$OLDSPEC" ] || { say "ERROR old spec $OLDSPEC missing"; finish 2; }
OLDSHA=$(head -1 "$R/$OLDL.exe.sha1" | cut -d' ' -f1); NOWSHA=$(sha1sum "$EXE" | cut -d' ' -f1)
[ "$OLDSHA" = "$NOWSHA" ] || { say "ERROR binary sha1 $NOWSHA differs from the one of the old run $OLDSHA: the comparison would be confounded"; finish 2; }
for L in $NEWL $CTLL; do
  [ ! -e "$R/$L.jsonl" ] && [ ! -e "$R/$L.stdout" ] && [ ! -e "$R/$L.sum.json" ] && [ ! -d "$R/$L-logs" ] || { say "ERROR a $L result already exists (never overwritten: move it away by hand)"; finish 2; }
done
need_floor "${FV_NVME:-/home/dan/clone-of-d}"
[ $CHECK = 1 ] || { busy && { say "ERROR box busy (a foreign measured job): refusing to start"; finish 3; }; }
s1=$(ls "${FV_DATA:-/home/dan/clone-of-d/Strata-data}"/models/IQ2_XS/*-00001-of-00002.gguf 2>/dev/null | head -1)
[ -n "$s1" ] && [ ! -L "$s1" ] || { say "ERROR IQ2_XS shard 1 missing or parked (symlink)"; finish 2; }
[ "$(df --output=source "$s1" | tail -1)" = "$(df --output=source /home/dan/clone-of-d | tail -1)" ] || say "WARN the IQ2_XS pack is not on the NVMe of /home/dan/clone-of-d"
[ -f "$TREE/configs/pancake/flashnext-iq2_xs-v0223-stock-hip.json" ] || { say "ERROR base preset missing in $TREE"; finish 2; }
# ---- spec copies (arms limited, arm logs re-pointed) + ROCm 10.2 rules + engine-read env + proof regexes vs the old engine logs
WORK=$(mktemp -d "${TMPDIR:-/tmp}/ftval4.XXXXXX") || { say "ERROR mktemp"; finish 2; }
mkspec() {   # mkspec LABEL  -> $WORK/LABEL.json
  "$PY" -I "$DV" mkspec "$OLDSPEC" "$WORK/$1.raw.json" --arms "$ARMS" --logdir "$R/$1-logs" > "$WORK/$1.mk" 2>&1 || { say "ERROR spec filter failed: $(head -3 "$WORK/$1.mk")"; rm -rf "$WORK"; finish 2; }
  "$PY" -I - "$WORK/$1.raw.json" "$WORK/$1.json" "$R/$1-logs" "$EXE" "$R/ft-logs" "$OLDL" <<'PYEOF' || { say "ERROR spec rules failed for $1 (see above)"; rm -rf "$WORK"; finish 2; }
import json, os, re, sys
src, dst, logdir, exe, oldlogs, oldlab = sys.argv[1:7]
txt = open(src).read()
s = json.loads(txt)
bad = []
if "core-10.0" in txt:
    bad.append("the spec names the old ROCm 10.0 tree")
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
base = s["arms"]["base"].get("env", {})
data = open(exe, "rb").read()
for name, a in s["arms"].items():
    for k, v in a.get("env", {}).items():
        if k.startswith("STRATA_") and base.get(k) != v and k.encode() not in data:
            bad.append("arm %s switch %s is not read by the engine binary (inert arm)" % (name, k))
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
  say "spec $1: $(tail -1 "$WORK/$1.mk")"
}
mkspec $NEWL; mkspec $CTLL
for L in $NEWL $CTLL; do mkdir -p "$WORK/lint$L"; cp "$WORK/$L.json" "$WORK/lint$L/"; "$PY" "$TREE/tools/pancake/spec_lint.py" --dir "$WORK/lint$L" > "$WORK/lint$L.log" 2>&1 || { say "ERROR spec_lint found a phantom arm reference ($L): $(head -3 "$WORK/lint$L.log")"; rm -rf "$WORK"; finish 2; }; done
set +u; [ -f "$ENVF" ] && . "$ENVF"; set -u          # cd dev27wt, ROCm 10.2 on LD_LIBRARY_PATH, ABTEST_PYTHON ...
case "${LD_LIBRARY_PATH:-}" in *core-10.2*) ;; *) [ "${FV_NOGATE:-0}" = 1 ] || { say "ERROR LD_LIBRARY_PATH after $ENVF has no the ROCm 10.2 tree"; rm -rf "$WORK"; finish 2; };; esac
case "${LD_LIBRARY_PATH:-}" in *core-10.0*) say "ERROR LD_LIBRARY_PATH names the ROCm 10.0 tree"; rm -rf "$WORK"; finish 2;; esac
PY=${ABTEST_PYTHON:-$PY}
cd "$TREE" || { say "ERROR no tree $TREE"; rm -rf "$WORK"; finish 2; }
HASPF=$("$PY" -I -c 'import json,sys;s=json.load(open(sys.argv[1]));print(1 if any(c.startswith("long") and not c.startswith("longdec") for c in s["cases"]) else 0)' "$WORK/$NEWL.json")
if [ "$HASPF" = 0 ]; then PMIN=0; else PMIN=1000; fi
say "regime canary floor PMIN=$PMIN (spec has a prefill case: $HASPF)"
TAIL="--tier screen --reps 1 --no-early-stop --regime-all --regime-prefill-min $PMIN --regime-retries 2 --regime-pause 10"
NEWF="--early-abort-load 0.8 --no-warmup-arm --early-anchor ecap-ref --early-anchor-redos 2 --early-max-stage 8 --early-waste-s 900"
# the driver argument check uses the driver's OWN parser (pf_harness_args.py reads the source of the file it is given; the new flags read os.environ in the parser section: names injected as builtins)
if [ -f "$PFH/pf_harness_args.py" ]; then
  for pair in "$DRV:$NEWL:$NEWF" "$LIVE.py:$CTLL:"; do
    drv=${pair%%:*}; rest=${pair#*:}; lab=${rest%%:*}; fl=${rest#*:}
    "$PY" -I -c 'import builtins, os, sys, runpy; builtins.os = os; builtins.sys = sys; f = sys.argv[1]; sys.argv = sys.argv[1:]; runpy.run_path(f, run_name="__main__")' "$PFH/pf_harness_args.py" --abtest "$drv" -- bench/specs/$lab.json $TAIL $fl --out "$R/$lab.jsonl" > "$WORK/args.$lab" 2>&1; arc=$?
    if [ $arc != 0 ]; then say "ERROR the driver rejects the arguments of $lab (rc $arc): $(head -3 "$WORK/args.$lab")"; rm -rf "$WORK"; finish 2; fi
    say "driver argument check $lab: $(head -1 "$WORK/args.$lab" | cut -c1-200)"
  done
fi
CMDN="$PY tools/pancake/abtest_ft3.py bench/specs/$NEWL.json $TAIL $NEWF --out $R/$NEWL.jsonl"
CMDC="$PY tools/pancake/abtest.py bench/specs/$CTLL.json $TAIL --out $R/$CTLL.jsonl"
if [ $CHECK = 1 ]; then say "check ok ftval4: $CMDN"; say "check ok ftval4 control: $CMDC"; echo "FTVAL_CHECK ok"; rm -rf "$WORK"; exit 0; fi
# ---- run (nothing below runs in --check)
mkdir -p "$R/$NEWL-logs" "$R/$CTLL-logs" "$R/ft-spec" || { say "ERROR mkdir"; rm -rf "$WORK"; finish 2; }
for L in $NEWL $CTLL; do cp "$WORK/$L.json" "$R/ft-spec/$L.json" && cp "$WORK/$L.json" "bench/specs/$L.json" || { say "ERROR cannot copy the spec $L"; rm -rf "$WORK"; finish 2; }; done
STOPF=$NR/$STAGE.sampler.stop; rm -f "$STOPF"
FT_EXE=$EXE FT_OUT=$R/$NEWL.environ FT_STOP=$STOPF sh "$FT/ft_envsample.sh" > /dev/null 2>&1 &
SAMP=$!
sha1sum "$EXE" > "$R/$NEWL.exe.sha1" 2>&1
sha1sum "$DRV" "$RULEF" "$LIVE.py" > "$R/$NEWL.driver.sha1" 2>&1
TD0=$(date +%s)
timeout -k 60 "$CAPS" $CMDN > "$R/$NEWL.stdout" 2>&1; rc=$?
TD1=$(date +%s)
echo $rc > "$R/$NEWL.rc.run"; say "part 1 (fixed driver) rc=$rc (124 = the cap of $CAPS s cut the run: read what ran; 2 = EARLY-FAIL: an arm has no record)"
TC0=$(date +%s)
timeout -k 60 "$CAPC" $CMDC > "$R/$CTLL.stdout" 2>&1; rcc=$?
TC1=$(date +%s)
echo $rcc > "$R/$CTLL.rc.run"; say "part 2 (stock driver, control) rc=$rcc"
: > "$STOPF"; sleep 1; wait "$SAMP" 2>/dev/null
sha1sum "$EXE" >> "$R/$NEWL.exe.sha1" 2>&1
[ "$(cut -d' ' -f1 "$R/$NEWL.exe.sha1" | sort | uniq -c | awk '$1!=2' | wc -l | tr -d ' ')" = 0 ] || say "WARN the binary changed during the run"
grep -a -i -E "verdict|PROMOTE|MUDDY|DRIFT|PROOF PROBLEM|INERT|EARLY-|GATE-|NOT-MEASURED|SLOW-KEPT|REGIME-PAUSE|no-warmup-arm" "$R/$NEWL.stdout" | tail -14 | tee -a "$NR/$STAGE.log"
for L in $NEWL $CTLL; do
  "$PY" -I "$FT/ft_sum.py" "$WORK/$L.json" "$R/$L.jsonl" --env-samples "$R/$NEWL.environ" --logs "$R/$L-logs" --out-json "$R/$L.sum.json" > "$R/$L.summary.txt" 2>&1
  tail -14 "$R/$L.summary.txt" | tee -a "$NR/$STAGE.log"
done
NEWDRV=$(awk -v a="$TD0" -v b="$TD1" 'BEGIN{printf "%.1f", (b-a)/60}')
CTLDRV=$(awk -v a="$TC0" -v b="$TC1" 'BEGIN{printf "%.1f", (b-a)/60}')
"$PY" -I "$DV" judge --old "$R/$OLDL" --new "$R/$NEWL" --ctl "$R/$CTLL" --anchor ecap-ref --arms base,ecap-ref,base-late --new-min "$NEWDRV" --ctl-min "$CTLDRV" --out "$R/$NEWL.dv.txt" 2>&1 | tee -a "$NR/$STAGE.log" | tail -14
grep -a '^DRIVER_VALIDATION2' "$R/$NEWL.dv.txt" 2>/dev/null | tee -a "$NR/$STAGE.log" || say "DRIVER_VALIDATION2 line missing (judge failed)"
say "stage minutes $(awk -v a="$T0" -v b="$(date +%s)" 'BEGIN{printf "%.1f", (b-a)/60}') (fixed driver $NEWDRV, stock control $CTLDRV)"
rm -rf "$WORK"
# the stage product is the verdict line: rc 0 when it was written (the part rcs are in the log and the dv file), else the driver rc (or 1)
grep -q '^DRIVER_VALIDATION2' "$R/$NEWL.dv.txt" 2>/dev/null && finish 0
finish "${rc:-1}"
