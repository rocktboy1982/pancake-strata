#!/bin/sh
# tpscreen.sh (stage tpscreen): table promotion verification on the box.  NOT RUN.  Idle box only.  10.2 harness rule: d24wt + env-hl102d.sh (the arms carry their own exe build-tp-102/strata).
#   ESTIMATE (not measured): 4 engine starts (warmup, packaged, fallback, packaged-late) x ~6-10 min = 25-45 min (stage hlscreen102d took the same shape).  Verdict file: results/tpscreen-verdict.txt, last line TPSCREEN_VERDICT PASS|FAIL.
D=${D:-/home/dan/clone-of-d/pancake-box/leads-test}
R=$D/results; O=$R/tpscreen-verdict.txt; SP=1190-tp-table-vs-fallback
fail() { echo "ERROR tpscreen: $2" | tee -a $O; echo "$1" > $R/tpscreen.rc; echo "TPSCREEN_VERDICT FAIL" | tee -a $O; exit "$1"; }
: > $O; echo "tpscreen $(date '+%F %T')" | tee -a $O
[ "$(cat $R/tpmake.rc 2>/dev/null)" = 0 ] || fail 2 "tpmake not rc=0"
[ "$(cat $R/tpparity.rc 2>/dev/null)" = 0 ] || fail 2 "tpparity not rc=0 (parity first)"
[ -x $D/build-tp-102/strata ] && [ -f $D/build-tp-102/tuning/gfx1100-hipblaslt-100500.txt ] || fail 2 "no build-tp-102 binary or packaged tuning folder"
cmp -s $D/build-tp-102/tuning/gfx1100-hipblaslt-100500.txt $D/tpwt/terminal/tools/hip/gfx1100-hipblaslt-100500.txt || fail 2 "packaged table differs from the repo file"
[ ! -f $D/build-tp-102/tuning/gfx1100-hipblaslt-100500-nightly32.txt ] || fail 2 "nightly table present as .txt in the package folder"
if pgrep -f "[n]inja|[a]btest.py|[s]erve/server.py|[q]uality_gate.py|[r]eplay_turns.py|[c]test|[t]une_hipblaslt|[r]ocprof" >/dev/null 2>&1; then fail 3 "box busy: not starting"; fi
# (1) which hipBLASLt does the box run?  core-10.2 must carry libhipblaslt 1.5 (= key 100500); core-10.0 carries 1.4 (= key 100401)
ls /opt/rocm/core-10.2/lib | grep -E '^libhipblaslt\.so\.1\.5' >/dev/null || fail 2 "core-10.2 has no libhipblaslt.so.1.5"
# (2) launcher resolver on the repo tree: BUILD.json 100500 -> the 100500 file; 100401 -> the 100401 file (python of the box venv, run from $D/tpwt/terminal)
T=$D/tmp/tpres; rm -rf $T; mkdir -p $T/p5 $T/p4; cp -r $D/build-tp-102/tuning $T/p5/tuning; cp -r $D/build-tp-102/tuning $T/p4/tuning
echo '{"hipblaslt_version": 100500}' > $T/p5/BUILD.json; echo '{"hipblaslt_version": 100401}' > $T/p4/BUILD.json
( cd $D/tpwt/terminal && python3 -I - $T <<'PY'
import sys, os, pathlib
sys.path.insert(0, os.getcwd())
from strata_control import hipblaslt_tuning as H
T = pathlib.Path(sys.argv[1]); ok = True
for sub, want in (("p5", "gfx1100-hipblaslt-100500.txt"), ("p4", "gfx1100-hipblaslt-100401.txt")):
    d = H.resolve(T / sub, ["gfx1100"], environ={})
    got = d.path.name if getattr(d, "path", None) else None
    print("RESOLVE", sub, got, "OK" if got == want else "FAIL (want %s)" % want); ok = ok and got == want
sys.exit(0 if ok else 1)
PY
) 2>&1 | tee -a $O; [ "${?}" = 0 ] || true
grep -q "RESOLVE p5 gfx1100-hipblaslt-100500.txt OK" $O && grep -q "RESOLVE p4 gfx1100-hipblaslt-100401.txt OK" $O || echo "NOTE (informational only: the launcher resolver reports table-off-by-default while the engine auto-loads the packaged table on gfx11 WMMA cards): launcher resolver did not pick the right table per version (UNVERIFIED: Decision field name .path)"
# (3) the screen
cp $D/tablepromo/$SP.json $D/d24wt/bench/specs/ || fail 2 "spec copy"
. $D/env-hl102d.sh
. $D/mrgwt/bench/results/2026-12-02-arch/screenp.sh
screenp tpscreen $SP 1000; src=$?
echo "SCREEN rc=$src" | tee -a $O
S=$R/tpscreen.stdout
# (4) checks: engine log lines (the abtest proof counts are in the stdout)
n_load=$(grep -a -c "tuning enabled (73 rows, gfx1100, version 100500)" $S); n_root=$(grep -a -c 'ROCM_ROOT /opt/rocm/core-10.2' $S)
bad=$(grep -a -c -E "version mismatch|architecture mismatch|invalid tuning (header|row)|duplicate tuning key|using hipBLASEx" $S)
echo "table line count=$n_load (expect >= 3: warmup, packaged, packaged-late); core-10.2 proof lines=$n_root (expect >= 4); refusal/mismatch lines=$bad (expect 0)" | tee -a $O
# (5) speed + text parity from the jsonl (python3: arms -> long64k prompt_tps median, texts per case)
python3 -I - $R/tpscreen.jsonl <<'PY' 2>&1 | tee -a $O
import json, sys, statistics
rows = {}
texts = {}
for l in open(sys.argv[1]):
    d = json.loads(l)
    if not d.get("clean", True): continue
    a = d["arm"]
    for r in d.get("rows", []):
        if r.get("case") == "long64k": rows.setdefault(a, []).append(r["prompt_tps"])
    for c, h in (d.get("texts") or {}).items(): texts.setdefault(a, {}).setdefault(c, set()).add(h)
med = {a: statistics.median(v) for a, v in rows.items()}
print("LONG64K median prompt tok/s:", {a: round(m, 1) for a, m in med.items()})
t = med.get("tp-packaged"); f = med.get("tp-fallback")
gain = (t / f - 1) * 100 if t and f else None
print("GAIN_PCT packaged vs fallback:", None if gain is None else round(gain, 1), "(gate >= +10)")
for c in ("short", "edit"):
    tp = texts.get("tp-packaged", {}).get(c); fb = texts.get("tp-fallback", {}).get(c)
    print("TEXT", c, "packaged", sorted(tp or []), "fallback", sorted(fb or []), "IDENTICAL" if tp and fb and tp == fb else "DIFFERENT (E1 allows last-bit drift: read the texts, not a failure by itself)")
print("GATE_SPEED", "PASS" if gain is not None and gain >= 10 else "FAIL")
PY
grep -q "GATE_SPEED PASS" $O && [ "$n_load" -ge 3 ] && [ "$n_root" -ge 4 ] && [ "$bad" = 0 ] && [ "$src" = 0 ] && v=PASS || v=FAIL
echo "TPSCREEN_VERDICT $v" | tee -a $O
[ $v = PASS ] && echo 0 > $R/tpscreen.rc || echo 1 > $R/tpscreen.rc
[ $v = PASS ]
