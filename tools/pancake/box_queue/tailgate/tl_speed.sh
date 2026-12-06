#!/bin/sh
# tl_speed.sh [--check]  (stage tl-q20-speed) - CLEAN Q2_0 speed confirm of the lowered ECAP cap (and ecap1) vs the exact reference.  Prepared on the PC 2026-12-04, NOT RUN, NOT queued.
# Owner question: every earlier Q2_0 cap speed row (q20r2ecap = spec 1303, screen tier) came from an order-effect run (base-late -22% on 32K, n=2 / 1).  Spec 1500 (tailgate/1500-tl-q20-clean-speed.json):
#   arms warmup, ref, ecap (ECAP=0 + MIN_ROWS 5 = the lowered gate), ecap1, ref-late, ecap-late; cases short, edit, longdec32k; ONE binary build-q20 (q20-r2) for all arms.
#   Confirm tier: A B B A rounds (odd rounds reversed), TL_REPS (default 4) independent engine starts per arm, 1 pass per start (TL_BLOCK=0): n=4 for every case (the screen had 2 / 2 / 1).
#   --outlier robust (a slow-state start is redone), --regime-all with the cold-prefill floor TL_PMIN (default 1500: measured fast Q2_0 32K starts 1590-1740 tok/s, load 1.04 GiB/s; slow ones 1018-1129 at 0.46 GiB/s) and load floor 0.8.
# Needs the REAL Q2_0 shard (stage tlret before, tlpark after).  Refuses (rc 2) on a symlink.  Disk: no copy; spill 2 GiB per engine; floor check TL_FLOOR_GIB (25).
# Estimate (LABELLED, not measured on confirm): 21 engine starts (warmup + 5 arms x 4) at ~2-3 min (q20r2ecap: 7 starts + 3 regime redos in 18 min) = 45-75 min; each redo +2-3.
# Results: $D/results/tl-q20-speed.{jsonl,stdout,rc,exe.sha1}, tl-q20-speed-summary.txt (tl_speedsum.py), engine logs $D/results/tl-q20-speed/<arm>-r<rep>-a<attempt>.engine.log.
# Never overwrites: refuses (rc 2) when results/tl-q20-speed.jsonl already has content (new result names, nothing deleted).
# --check: guards + spec + the command line; starts nothing.
set -u
TL_HERE=$(cd "$(dirname "$0")" && pwd)
[ -f "${TL_ENVFILE:-/home/dan/clone-of-d/pancake-box/leads-test/env-p24.sh}" ] || { echo "no env file"; exit 2; }
set +u; . "${TL_ENVFILE:-/home/dan/clone-of-d/pancake-box/leads-test/env-p24.sh}" || exit 1; set -u   # D, ABTEST_PYTHON, rocm env (cd p24wt)
R=${TL_RESULTS:-$D/results}; W=${TL_W:-$D/tailgate}
DATA=${TL_DATA:-/home/dan/clone-of-d/Strata-data}; NVME=${TL_NVME:-/home/dan/clone-of-d}
EXE=${TL_EXE:-$D/build-q20/strata}; FLOOR=${TL_FLOOR_GIB:-25}
SHARD=$DATA/models/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
SPECN=1500-tl-q20-clean-speed; LABEL=tl-q20-speed
REPS=${TL_REPS:-4}; BLOCK=${TL_BLOCK:-0}; PMIN=${TL_PMIN:-1500}
mkdir -p "$R" 2>/dev/null
fail() { echo "ERROR $LABEL: $2" > "$R/$LABEL.stdout"; echo "$1" > "$R/$LABEL.rc"; echo "$LABEL DONE rc=$1: $2"; exit "$1"; }
free_gib() { df -BG --output=avail "$1" 2>/dev/null | tail -1 | tr -dc 0-9; }
PY=${ABTEST_PYTHON:-python3}
[ -x "$EXE" ] || fail 2 "missing executable $EXE (the q20r2make build)"
grep -qx 0 "$D/results/q20r2make.rc" 2>/dev/null || fail 2 "results/q20r2make.rc is not 0"
[ ! -L "$SHARD" ] && [ -f "$SHARD" ] || fail 2 "Q2_0 shard missing or a symlink to the HDD (stage tlret not done, or another window parked it)"
[ -f "$W/$SPECN.json" ] && [ -f "$W/tl_speedsum.py" ] || fail 2 "missing $W/$SPECN.json or tl_speedsum.py"
[ -f tools/pancake/abtest.py ] && [ -f "$D/mrgwt/bench/results/2026-12-02-arch/screenp.sh" ] || fail 2 "no abtest tool in $(pwd)"
f=$(free_gib "$NVME"); [ "${f:-0}" -ge "$FLOOR" ] || fail 3 "free space ${f:-?} GiB on $NVME < $FLOOR GiB floor"
$PY - "$W/$SPECN.json" "$EXE" <<'PYEOF' || fail 2 "spec check failed (exe of an arm != $EXE, or arms/cases wrong)"
import json, sys
s = json.load(open(sys.argv[1]))
exe = sys.argv[2]
assert list(s["arms"]) == ["warmup", "ref", "ecap", "ecap1", "ref-late", "ecap-late"], list(s["arms"])
assert s["cases"] == ["short", "edit", "longdec32k"], s["cases"]
for n, a in s["arms"].items():
    assert a["exe"] == exe, (n, a["exe"])
    e = a["env"]
    exp = {"ecap": {"STRATA_VERIFY_ECAP": "0", "STRATA_VERIFY_ECAP_MIN_ROWS": "5"}, "ecap-late": {"STRATA_VERIFY_ECAP": "0", "STRATA_VERIFY_ECAP_MIN_ROWS": "5"}, "ecap1": {"STRATA_VERIFY_ECAP": "1"}}.get(n, {})
    got = {k: e[k] for k in e if k.startswith("STRATA_VERIFY") or k.startswith("STRATA_ROUTE")}
    assert got == exp, (n, got, exp)
print("spec ok: 6 arms, exe", exe)
PYEOF
WU=""; [ "$BLOCK" -gt 0 ] && WU="--warmup 1"
CMD="$PY tools/pancake/abtest.py bench/specs/$SPECN.json --tier confirm --reps $REPS --block $BLOCK $WU --outlier robust --reclaim-max 3 --no-early-stop --regime-all --regime-prefill-min $PMIN --regime-retries 2 --regime-pause 10 --out $R/$LABEL.jsonl"
if [ "${1:-}" = "--check" ]; then echo "check ok. command: $CMD"; exit 0; fi
if [ -s "$R/$LABEL.jsonl" ]; then fail 2 "$R/$LABEL.jsonl already has content (never overwritten: pick a new label / move it away by hand)"; fi
cp "$W/$SPECN.json" bench/specs/ || fail 2 "cannot copy the spec into $(pwd)/bench/specs"
sha1sum "$EXE" > "$R/$LABEL.exe.sha1" 2>&1
timeout -k 100 "${TL_SPEED_TIMEOUT:-14400}" $CMD > "$R/$LABEL.stdout" 2>&1
rc=$?
echo $rc > "$R/$LABEL.rc"
sha1sum "$EXE" >> "$R/$LABEL.exe.sha1" 2>&1
$PY "$W/tl_speedsum.py" "$R/$LABEL.jsonl" "$R/$LABEL" "$R/$LABEL-summary.txt" >> "$R/$LABEL.stdout" 2>&1
grep -q "PROOF PROBLEM" "$R/$LABEL-summary.txt" 2>/dev/null && PROOF=PROBLEM || PROOF=ok
echo "TLSPEED_DONE rc=$rc proof=$PROOF reps=$REPS block=$BLOCK pmin=$PMIN" >> "$R/$LABEL.stdout"
exit $rc
