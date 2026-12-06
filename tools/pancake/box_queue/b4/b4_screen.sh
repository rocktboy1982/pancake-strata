#!/bin/sh
# b4_screen.sh screen|trace [--check]   (stages b4screen / b4trace)  B4 TELEMETRY BOX RUN.  Prepared on the PC 2026-12-04, NOT RUN, NOT queued.  Needs stage b4make (build-b4, worktree b4wt) first.
# Branch tx-b4-telemetry (b7d4dbf75 on origin/dev 48e50a926): STRATA_TELEMETRY=1 (per-request telemetry line: hit / PCIe / tier shares, expert union per verify window, CPU-critical windows) and
# STRATA_WINDOW_TRACE_TIMING=1 (timing in the window trace).  Exactness class E0 = observe only, both default off.
#   screen  spec 1470 (the audited copy of scratchpad audit3): arms warmup, off, on, on-trace, off-late; cases short, edit, longdec32k; IQ2_XS stack (spec 1451 'ref' recipe, DECODE_TIMING on in every arm);
#           ONE binary build-b4.  Confirm tier: A B B A rounds, B4_REPS (default 3) independent engine starts per arm, 1 pass per start, --outlier robust, regime canary on every start (cold 32K prefill floor B4_PMIN 1900,
#           the screen() floor for longdec32k).  QUESTION: does telemetry cost <= the decode noise floor (3.7%, MEASURED same-shape) on short / edit / longdec32k?  Do the log lines appear and agree
#           (b4_sum.py cross-check through telemetry_parse.py: hit / pcie vs the 'decode expert cache hit rate' line, rows histogram, cpu_exposed vs DECODE_TIMING)?
#           ESTIMATE (not measured): 13 starts x 2.5-3.3 min = 32-43 min (spec 1470's own note says ~30 min for a screen-tier pass; the confirm tier has 3 starts per arm).
#   trace   THE ONE FOLLOW-UP (documented, owner rule: one follow-up per feature): spec 1471 = ONE engine start of build-b4 with STRATA_TELEMETRY=1, STRATA_WINDOW_TRACE=$D/b4/trace-edit.stwt, STRATA_WINDOW_TRACE_TIMING=1,
#           answering the harness EDIT request 1 warm-up + 4 measured passes (--warmup 1 --block 4): ~5 edit requests.  Then b4_curve.py and wtrace.py --union-hist --cpu-critical on the file ->
#           results/b4trace-curve.{txt,json}, results/b4trace-wtrace.txt = the per-M window cost curve and the expert-union counts (input of expert-aware draft selection, leads AF3 / AF7).  ESTIMATE 5-8 min.
#           Refused (rc 2) unless results/b4screen-summary.txt says 'B4 proof=ok' (B4_FORCE=1 overrides).
# Results: $D/results/b4screen.{jsonl,stdout,rc,exe.sha1}, b4screen-summary.txt, engine logs in $D/results/b4screen/ ; trace stage: b4trace.*, b4trace-curve.*, b4trace-wtrace.txt, $D/b4/trace-edit.stwt.
# Never overwrites (a non-empty jsonl = rc 2; the trace file of a previous run = rc 2).  No copy; spill 2 GiB per engine.  Trace cap 256 MiB (spec env).
# Overrides (stub dry run only): B4_D, B4_ENVFILE, B4_EXE, B4_DATA, B4_NVME, B4_FLOOR_GIB (25), B4_REPS, B4_PMIN, B4_TIMEOUT (4500 s screen / 1500 s trace), B4_FORCE.
# --check: guards + spec + the command line; starts nothing.
set -u
MODE=${1:-}
case "$MODE" in
  screen) LABEL=b4screen; SPECN=1470-b4-telemetry-overhead;;
  trace)  LABEL=b4trace;  SPECN=1471-b4-trace-edit;;
  *) echo "usage: $0 screen|trace [--check]"; exit 2;;
esac
ENVFILE=${B4_ENVFILE:-/home/dan/clone-of-d/pancake-box/leads-test/env-p24.sh}
[ -f "$ENVFILE" ] || { echo "no env file $ENVFILE"; exit 2; }
unset STRATA_RAM_KEEP_GIB CAP
set +u; . "$ENVFILE" || exit 1; set -u                                  # D, ABTEST_PYTHON, ROCm env (cd p24wt)
D=${B4_D:-$D}
HERE=$(cd "$(dirname "$0")" && pwd)
R=$D/results; W=$HERE; WT=$D/b4wt
EXE=${B4_EXE:-$D/build-b4/strata}
DATA=${B4_DATA:-/home/dan/clone-of-d/Strata-data}; NVME=${B4_NVME:-/home/dan/clone-of-d}
FLOOR=${B4_FLOOR_GIB:-25}; REPS=${B4_REPS:-3}; PMIN=${B4_PMIN:-1900}
SHARD=$DATA/models/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf; PACKDIR=$DATA/packs/iq2_xs
TRACE=$D/b4/trace-edit.stwt
mkdir -p "$R" 2>/dev/null
fail() {   # a refusal never overwrites the rc / stdout of a finished run (a non-empty jsonl): it goes to results/LABEL.refused.HHMMSS
  if [ -s "$R/$LABEL.jsonl" ]; then echo "ERROR $LABEL rc=$1: $2" > "$R/$LABEL.refused.$(date +%H%M%S)"
  else echo "ERROR $LABEL: $2" > "$R/$LABEL.stdout"; echo "$1" > "$R/$LABEL.rc"; fi
  echo "$LABEL DONE rc=$1: $2"; exit "$1"
}
free_gib() { df -BG --output=avail "$1" 2>/dev/null | tail -1 | tr -dc 0-9; }
PY=${ABTEST_PYTHON:-python3}
grep -qx 0 "$R/b4make.rc" 2>/dev/null || fail 2 "results/b4make.rc is not 0 (stage b4make: build-b4 not built)"
[ -x "$EXE" ] || fail 2 "missing executable $EXE (stage b4make)"
[ -d "$D/b4" ] || fail 2 "no $D/b4 (the trace dir; b4make creates it)"
[ -f "$W/$SPECN.json" ] && [ -f "$W/b4_sum.py" ] && [ -f "$W/b4_curve.py" ] || fail 2 "missing $W/$SPECN.json, b4_sum.py or b4_curve.py"
for x in tools/pancake/abtest.py tools/pancake/telemetry_parse.py tools/pancake/trace/wtrace.py engine/include/strata/core/telemetry.hpp; do
  [ -f "$WT/$x" ] || fail 2 "missing $WT/$x (the B4 worktree of stage b4make)"
done
grep -q "telemetry_parse" "$WT/tools/pancake/abtest.py" || fail 2 "$WT/tools/pancake/abtest.py has no telemetry attach: not the B4 harness"
[ "$EXE" -nt "$WT/engine/include/strata/core/telemetry.hpp" ] || fail 2 "$EXE is older than telemetry.hpp: rebuild (stage b4make)"
git -C "$WT" log --oneline -1 2>/dev/null | grep -q "B4 built-in telemetry" || fail 2 "the head of $WT is not the B4 telemetry commit (git log -1)"
[ ! -L "$SHARD" ] && [ -f "$SHARD" ] || fail 2 "pack shard $SHARD missing or a symlink to the HDD"
[ -d "$PACKDIR" ] || fail 2 "pack dir $PACKDIR missing"
f=$(free_gib "$NVME"); [ "${f:-0}" -ge "$FLOOR" ] || fail 3 "free space ${f:-?} GiB on $NVME < $FLOOR GiB floor"
for s in "strata telemetry: req=%lld tokens=%lld windows=%lld" "window records carry the host timing (STRATA_WINDOW_TRACE_TIMING)"; do
  n=$(grep -a -c -F -- "$s" "$EXE"); [ "${n:-0}" -ge 1 ] || fail 2 "string '$s' not in $EXE: the arms would be inert"
done
if [ "$MODE" = trace ] && [ "${B4_FORCE:-0}" != 1 ]; then
  grep -q "B4 proof=ok" "$R/b4screen-summary.txt" 2>/dev/null || fail 2 "results/b4screen-summary.txt has no 'B4 proof=ok': the screen did not prove the lines (B4_FORCE=1 overrides)"
fi
$PY - "$W/$SPECN.json" "$EXE" "$MODE" "$D" <<'PYEOF' || fail 2 "spec check failed (exe of an arm != $EXE, arms / env wrong)"
import json, sys
s = json.load(open(sys.argv[1])); exe, mode, D = sys.argv[2:5]
a = s["arms"]
for n, x in a.items():
    assert x["exe"] == exe, (n, x["exe"])
    e = x["env"]
    assert not e.get("STRATA_WINDOW_TRACE") or e["STRATA_WINDOW_TRACE"].startswith(D + "/b4/"), (n, e.get("STRATA_WINDOW_TRACE"))
if mode == "screen":
    assert list(a) == ["warmup", "off", "on", "on-trace", "off-late"], list(a)
    assert s["cases"] == ["short", "edit", "longdec32k"], s["cases"]
    for n in a:
        e = a[n]["env"]
        assert ("STRATA_TELEMETRY" in e) == (n in ("on", "on-trace")), (n, e)
        assert ("STRATA_WINDOW_TRACE" in e) == (n == "on-trace"), (n, e)
        assert (e.get("STRATA_WINDOW_TRACE_TIMING") == "1") == (n == "on-trace"), (n, e)
    off = {k: v for k, v in a["off"]["env"].items()}
    for n in ("on", "on-trace"):
        extra = {k for k in a[n]["env"] if k not in off}
        assert extra <= {"STRATA_TELEMETRY", "STRATA_WINDOW_TRACE", "STRATA_WINDOW_TRACE_TIMING", "STRATA_WINDOW_TRACE_MAX_MB"}, (n, extra)
else:
    assert list(a) == ["trace"] and s["cases"] == ["edit"], (list(a), s["cases"])
    e = a["trace"]["env"]
    assert e["STRATA_TELEMETRY"] == "1" and e["STRATA_WINDOW_TRACE_TIMING"] == "1" and e["STRATA_WINDOW_TRACE"].endswith("/b4/trace-edit.stwt"), e
print("spec ok:", mode, ",".join(a), "cases", ",".join(s["cases"]), "exe", exe)
PYEOF
OUTP=$R/$LABEL.jsonl
if [ "$MODE" = screen ]; then
  CMD="$PY tools/pancake/abtest.py bench/specs/$SPECN.json --tier confirm --reps $REPS --block 0 --outlier robust --reclaim-max 3 --no-early-stop --regime-all --regime-prefill-min $PMIN --regime-retries 2 --regime-pause 10 --out $OUTP"
  TMO=${B4_TIMEOUT:-4500}
else
  CMD="$PY tools/pancake/abtest.py bench/specs/$SPECN.json --tier confirm --reps 1 --block 4 --warmup 1 --no-early-stop --out $OUTP"
  TMO=${B4_TIMEOUT:-1500}
fi
if [ "${2:-}" = "--check" ]; then echo "check ok. harness tree $WT. command: $CMD"; exit 0; fi
[ -s "$OUTP" ] && fail 2 "$OUTP already has content (never overwritten: move it away by hand or pick a new label)"
if [ "$MODE" = trace ] && [ -s "$TRACE" ]; then fail 2 "$TRACE exists already (never overwritten: move it away by hand)"; fi
cd "$WT" || fail 2 "cannot cd $WT"
cp "$W/$SPECN.json" bench/specs/ || fail 2 "cannot copy the spec into $WT/bench/specs"
sha1sum "$EXE" > "$R/$LABEL.exe.sha1" 2>&1
timeout -k 100 "$TMO" $CMD > "$R/$LABEL.stdout" 2>&1
rc=$?
echo $rc > "$R/$LABEL.rc"
sha1sum "$EXE" >> "$R/$LABEL.exe.sha1" 2>&1
if [ "$MODE" = screen ]; then
  $PY "$W/b4_sum.py" "$OUTP" "$R/$LABEL" "$R/$LABEL-summary.txt" "$WT" >> "$R/$LABEL.stdout" 2>&1
  grep -q "B4 PROOF PROBLEM" "$R/$LABEL-summary.txt" 2>/dev/null && PROOF=PROBLEM || PROOF=ok
  echo "B4SCREEN_DONE rc=$rc proof=$PROOF reps=$REPS pmin=$PMIN" >> "$R/$LABEL.stdout"
else
  # the trace is what counts: a summary error of a single-arm run does not void it
  ls -l --time-style=+%F_%T "$TRACE" >> "$R/$LABEL.stdout" 2>&1
  $PY "$WT/tools/pancake/trace/wtrace.py" "$TRACE" --union-hist --cpu-critical > "$R/$LABEL-wtrace.txt" 2>&1
  $PY "$W/b4_curve.py" "$TRACE" "$R/$LABEL-curve" "$WT" >> "$R/$LABEL.stdout" 2>&1
  crc=$?
  grep -c "strata telemetry: req=" "$R/$LABEL/"*.engine.log >> "$R/$LABEL.stdout" 2>&1
  echo "B4TRACE_DONE rc=$rc curve_rc=$crc trace=$TRACE" >> "$R/$LABEL.stdout"
  [ $crc -eq 0 ] && [ -s "$TRACE" ] && [ $rc -ne 0 ] && echo "NOTE: abtest rc=$rc but the trace and the curve exist (a one-arm run's summary may fail): the curve is usable" >> "$R/$LABEL.stdout" && rc=0
  echo $rc > "$R/$LABEL.rc"
fi
exit $rc
