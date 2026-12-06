#!/bin/sh
# dm_acc.sh (stage dmacc): OFFLINE ACCEPTANCE of Q2_0 (and IQ2_XS) as drafter for the IQ3_S pack.  Prepared on the PC 2026-12-03 (model: qg_q20.sh), NOT RUN, NOT queued.
# Needs on the box: the folder this file lives in at $D/dualmode (dm-acc-spec.json, dm_common.sh, accept_model.py); $D/p24wt (positives + guard tree: tools/pancake/ and bench/quality/set-v2.json
# of the quality gate); $D/build-p24 built; the Q2_0 and IQ3_S shards REAL files (not the HDD symlink: stage q20ret done, q20park2 NOT yet run).
# Engine starts (sequential, one model in memory at a time; the arena of IQ3_S is 46.84 GiB, Q2_0 31.64 GiB, IQ2_XS 33 GiB): fill (IQ3_S greedy text), ref-a, ref-b, q20, iq2xs = 5 starts.
# ESTIMATE (not measured; qgiq3s: 6 starts = 52 min): 45-55 min.  Results: $D/results/dmacc* ; the analysis lines are in results/dmacc-accept.txt.
# Disk: TSVs/logs < 100 MB, engine conversation spill capped at 2048 MiB per start by the spec; floor 25 GB free on the nvme checked first.
. /home/dan/clone-of-d/pancake-box/leads-test/env-p24.sh || exit 1      # cd $D/p24wt, ABTEST_PYTHON, rocm env, SPEC_EXE
. $D/dualmode/dm_common.sh || exit 1
mkdir -p "$R/dmacc-engine" || exit 1
O=$R/dmacc; SPEC=$G/dm-acc-spec.json; mkdir -p "$O"
need_real dmacc "$MQ20"; need_real dmacc "$MIQ3"; need_real dmacc "$MXS"
[ -f "$SPEC" ] || fin dmacc 2 "no $SPEC"
[ -x "$SPEC_EXE" ] || fin dmacc 2 "no $SPEC_EXE"
[ -f "$G/accept_model.py" ] || fin dmacc 2 "no $G/accept_model.py"
need_disk dmacc
need_quiet dmacc
export CAP=58G                          # the scope memory cap of the arena arms, as qg for the IQ3_S arena arms
unset STRATA_RAM_KEEP_GIB
SET=$O/set-dmacc-pending.json
$ABTEST_PYTHON - bench/quality/set-v2.json "$SET" <<'PYEOF' || fin dmacc 2 "cannot write the pending set"
import json, sys
st = json.load(open(sys.argv[1]))
for it in st["items"]:
    it["cont"] = None           # every continuation is written by the first arm (the IQ3_S target), prompts unchanged
st["about"] = "set-v2 prompts, continuations written by the IQ3_S target arm (--fill), dmacc 2026-12-03"
json.dump(st, open(sys.argv[2], "w"), separators=(",", ":"))
PYEOF
$ABTEST_PYTHON tools/pancake/quality_gate.py "$SPEC" --out "$O" --set "$SET" --fill --dry-run > "$R/dmacc.dry.txt" 2>&1 || { cat "$R/dmacc.dry.txt"; fin dmacc 2 "dry run of the plan failed"; }
timeout -k 100 9000 $ABTEST_PYTHON tools/pancake/quality_gate.py "$SPEC" --out "$O" --set "$SET" --fill --near-tie > "$R/dmacc.stdout" 2>&1
rc=$?
[ -f "$O/set.filled.json" ] && cp "$O/set.filled.json" "$R/dmacc-set.filled.json"
: > "$R/dmacc-accept.txt"
for c in q20 iq2xs; do
  if [ -f "$O/$c.tsv" ] && [ -f "$O/ref-a.tsv" ] && [ -f "$O/ref-b.tsv" ]; then
    echo "=== drafter pack $c vs target IQ3_S (ref-a), noise ref-b ===" >> "$R/dmacc-accept.txt"
    $ABTEST_PYTHON "$G/accept_model.py" analyze --ref "$O/ref-a.tsv" --ref2 "$O/ref-b.tsv" --cand "$O/$c.tsv" --json "$R/dmacc-$c-accept.json" \
      --td 7.7,10,15 --tt 10.5,12 --g 0.05,0.15,0.3 --mtp-rate 100 >> "$R/dmacc-accept.txt" 2>&1
  else
    echo "no TSV for $c (scoring failed): see $R/dmacc.stdout" >> "$R/dmacc-accept.txt"
  fi
done
for a in q20 iq2xs; do [ -f "$O/$a.verdict.txt" ] && cp "$O/$a.verdict.txt" "$R/dmacc-$a.verdict.txt"; done
tail -40 "$R/dmacc-accept.txt"
fin dmacc $rc "quality gate rc; accept_model output in results/dmacc-accept.txt"
