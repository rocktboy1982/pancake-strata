#!/bin/sh
# mp_speed.sh [--check]  (stage mpminp) - SPEC-MIN-P cutoff A/B on the IQ2_XS stack, spec 1650.  Prepared on the PC 2026-12-04, NOT RUN, NOT queued.
# Arms (drafting = mtp on every arm: under drafting auto the server swaps the preset for DFlash2 and STRIPS --spec-min-p, see the spec note): warmup, base (--spec-min-p 0.5 = the preset), minp06, minp07, minp08, base-late.
# ONE binary: $D/build-dm/strata (stage dmmake; the same as dmscreen).  Runs from the dm-policy tree $D/dmwt (its server + abtest = the tree dmscreen ran in).
# Confirm tier: A B B A rounds, MP_REPS (default 3) independent engine starts per arm, 1 pass per start, --outlier robust, regime canary (cold prefill floor MP_PMIN default 1000 = the floor dmscreen ran with; load floor 0.8).
# MP_LEAN=1: arms warmup, base, minp07, base-late only (10 starts instead of 16).
# Results: $D/results/mpminp.{jsonl,stdout,rc,exe.sha1}, mpminp-summary.txt (mp_sum.py), engine logs $D/results/mpminp/<arm>-r<rep>-a<attempt>.engine.log.
# Never overwrites: refuses (rc 2) when results/mpminp.jsonl already has content.  --check: guards + spec + the command line; starts nothing.
set -u
MP_HERE=$(cd "$(dirname "$0")" && pwd)
D=${MP_D:-/home/dan/clone-of-d/pancake-box/leads-test}
ENVF=${MP_ENVFILE:-$D/env-p24.sh}
[ -f "$ENVF" ] || { echo "no env file $ENVF"; exit 2; }
set +u; . "$ENVF" || exit 1; set -u          # D, ABTEST_PYTHON, rocm env (the file cds into p24wt; we cd to the dm tree below)
R=${MP_RESULTS:-$D/results}; W=${MP_W:-$D/mp}; TREE=${MP_TREE:-$D/dmwt}
NVME=${MP_NVME:-/home/dan/clone-of-d}; EXE=${MP_EXE:-$D/build-dm/strata}; FLOOR=${MP_FLOOR_GIB:-25}
DATA=${MP_DATA:-/home/dan/clone-of-d/Strata-data}
SPECN=1650-mp-minp-cutoff; LABEL=mpminp
REPS=${MP_REPS:-3}; PMIN=${MP_PMIN:-1000}; LEAN=${MP_LEAN:-0}
mkdir -p "$R" 2>/dev/null
fail() { echo "ERROR $LABEL: $2" > "$R/$LABEL.stdout"; echo "$1" > "$R/$LABEL.rc"; echo "$LABEL DONE rc=$1: $2"; exit "$1"; }
free_gib() { df -BG --output=avail "$1" 2>/dev/null | tail -1 | tr -dc 0-9; }
PY=${ABTEST_PYTHON:-python3}
[ -x "$EXE" ] || fail 2 "missing executable $EXE (stage dmmake)"
grep -qx 0 "$R/dmmake.rc" 2>/dev/null || fail 2 "results/dmmake.rc is not 0"
[ -d "$TREE/terminal/serve" ] || fail 2 "no dm tree $TREE"
[ -f "$W/$SPECN.json" ] && [ -f "$W/mp_sum.py" ] || fail 2 "missing $W/$SPECN.json or mp_sum.py"
[ -f "$TREE/tools/pancake/abtest.py" ] || fail 2 "no abtest tool in $TREE"
[ -d "$DATA/mtp/rt" ] || fail 2 "no MTP head dir $DATA/mtp/rt (drafting mtp needs it)"
f=$(free_gib "$NVME"); [ "${f:-0}" -ge "$FLOOR" ] || fail 3 "free space ${f:-?} GiB on $NVME < $FLOOR GiB floor"
cd "$TREE" || fail 2 "cannot cd $TREE"
SPECF=$SPECN
if [ "$LEAN" = 1 ]; then
  SPECF=$SPECN-lean
  $PY - "$W/$SPECN.json" "$W/$SPECF.json" <<'PYEOF' || fail 2 "cannot write the lean spec"
import json, sys
s = json.load(open(sys.argv[1]))
keep = ["warmup", "base", "minp07", "base-late"]
s["arms"] = {k: s["arms"][k] for k in keep}; s["proof"] = {k: s["proof"][k] for k in keep}
s["note"] = "LEAN copy (MP_LEAN=1: minp06 and minp08 dropped). " + s["note"]
json.dump(s, open(sys.argv[2], "w"), indent=1)
PYEOF
fi
$PY - "$W/$SPECF.json" "$EXE" "$LEAN" <<'PYEOF' || fail 2 "spec check failed (exe of an arm != $EXE, arms / cases / cutoffs wrong)"
import json, sys
s = json.load(open(sys.argv[1])); exe = sys.argv[2]; lean = sys.argv[3] == "1"
want = ["warmup", "base", "minp07", "base-late"] if lean else ["warmup", "base", "minp06", "minp07", "minp08", "base-late"]
assert list(s["arms"]) == want, list(s["arms"])
assert s["cases"] == ["short", "edit", "longdec32k"], s["cases"]
cut = {"base": None, "warmup": None, "base-late": None, "minp06": "0.6", "minp07": "0.7", "minp08": "0.8"}
for n, a in s["arms"].items():
    assert a["exe"] == exe, (n, a["exe"])
    assert a.get("drafting") == "mtp", (n, a.get("drafting"))
    assert a["args"].get("--spec-min-p") == cut[n], (n, a["args"])
    assert not any(k.startswith("STRATA_VERIFY") or k.startswith("STRATA_ROUTE") or k.startswith("STRATA_SPEC") or k.startswith("STRATA_REQUEST") for k in a["env"]), (n, a["env"])
print("spec ok:", len(s["arms"]), "arms, exe", exe)
PYEOF
CMD="$PY tools/pancake/abtest.py bench/specs/$SPECF.json --tier confirm --reps $REPS --block 0 --outlier robust --reclaim-max 3 --no-early-stop --regime-all --regime-prefill-min $PMIN --regime-retries 2 --regime-pause 10 --out $R/$LABEL.jsonl"
if [ "${1:-}" = "--check" ]; then echo "check ok. lean=$LEAN reps=$REPS pmin=$PMIN. command: $CMD"; exit 0; fi
if [ -s "$R/$LABEL.jsonl" ]; then fail 2 "$R/$LABEL.jsonl already has content (never overwritten: move it away by hand)"; fi
cp "$W/$SPECF.json" bench/specs/ || fail 2 "cannot copy the spec into $TREE/bench/specs"
sha1sum "$EXE" > "$R/$LABEL.exe.sha1" 2>&1
timeout -k 100 "${MP_TIMEOUT:-5400}" $CMD > "$R/$LABEL.stdout" 2>&1
rc=$?
echo $rc > "$R/$LABEL.rc"
sha1sum "$EXE" >> "$R/$LABEL.exe.sha1" 2>&1
# the engine logs of the attempts: abtest keeps them in its work dir (the .jsonl name without the extension)
WORK=$R/$LABEL
$PY "$W/mp_sum.py" "$R/$LABEL.jsonl" "$WORK" "$R/$LABEL-summary.txt" >> "$R/$LABEL.stdout" 2>&1
grep -q "PROOF PROBLEM" "$R/$LABEL-summary.txt" 2>/dev/null && PROOF=PROBLEM || PROOF=ok
echo "MPMINP_DONE rc=$rc proof=$PROOF reps=$REPS lean=$LEAN pmin=$PMIN" >> "$R/$LABEL.stdout"
exit $rc
