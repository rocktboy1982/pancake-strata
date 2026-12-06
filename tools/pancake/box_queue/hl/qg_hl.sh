#!/bin/sh
# qg_hl.sh (stage hlqg): token-forcing quality gate for the hipBLASLt table-health question (T1 / T13), GUARDED: a no-op (rc 0) unless $D/state/hlqg.go exists (the coordinator touches it after reading hlscreen).
# Model of qg_q20.sh.  Arms of hl-gate-spec.json: ref (100401 table, ROCm 10.0) scored twice = the noise (ref-a / ref-b), then fallback (hipblasGemmEx) and heuristic (library first answer).
# QG_MODE=fill (default): continuations written by the reference arm itself (one extra engine start).  ESTIMATE (not measured; scaled from qg_q20's 55-65 min for 4 starts): 5 engine starts = 60-80 min.  NOT RUN (PC session 2026-12-03).
D=/home/dan/clone-of-d/pancake-box/leads-test; R=$D/results
[ -f $D/state/hlqg.go ] || { echo "hlqg: no state/hlqg.go marker: no-op"; exit 0; }
. $D/env-p24.sh || exit 1
G=$D/hl; O=$R/hlqg; SPEC=$G/hl-gate-spec.json
mkdir -p "$O" "$R/hl-gates" || exit 1
unset STRATA_RAM_KEEP_GIB CAP
[ -f "$SPEC" ] || { echo "no $SPEC" > "$R/hlqg.stdout"; echo 2 > "$R/hlqg.rc"; exit 2; }
for e in $D/build-d24/strata; do [ -x $e ] || { echo "no $e" > "$R/hlqg.stdout"; echo 2 > "$R/hlqg.rc"; exit 2; }; done
MODE=${QG_MODE:-fill}
if [ "$MODE" = fixed ]; then SET=bench/quality/set-v2.json; FILL=""
else
  SET=$O/set-hl-pending.json; FILL="--fill"
  $ABTEST_PYTHON - bench/quality/set-v2.json "$SET" <<'PYEOF' || { echo 2 > "$R/hlqg.rc"; exit 2; }
import json, sys
st = json.load(open(sys.argv[1]))
for it in st["items"]:
    it["cont"] = None
st["about"] = "set-v2 prompts, continuations written by the hipBLASLt reference arm (--fill), hlqg"
json.dump(st, open(sys.argv[2], "w"), separators=(",", ":"))
PYEOF
fi
$ABTEST_PYTHON tools/pancake/quality_gate.py "$SPEC" --out "$O" --set "$SET" $FILL --dry-run > "$R/hlqg.dry.txt" 2>&1 || { echo 2 > "$R/hlqg.rc"; cat "$R/hlqg.dry.txt"; exit 2; }
timeout -k 100 9000 $ABTEST_PYTHON tools/pancake/quality_gate.py "$SPEC" --out "$O" --set "$SET" $FILL --near-tie > "$R/hlqg.stdout" 2>&1
rc=$?; echo $rc > "$R/hlqg.rc"
for a in fallback heuristic; do [ -f "$O/$a.verdict.txt" ] && cp "$O/$a.verdict.txt" "$R/hlqg-$a.verdict.txt"; done
echo "HLQG_DONE rc=$rc mode=$MODE"; exit $rc
