#!/bin/sh
# dm_hyb.sh (stage dmhyb): GATE of hybrid packs chosen from the sensitivity table vs the pure IQ3_S reference.  Prepared on the PC 2026-12-03, NOT RUN, NOT queued.
# Needs: stage dmsens done (results/dmsens-sens.json), dmacc-set.filled.json.  Plans are generated mechanically with layer_sens.py downgrade from the table: layers taken from the Q2_0 pack
# until 4 / 8 / 12 GiB of arena are freed (least damage per freed byte first); hyb-dn4, hyb-dn8, hyb-dn12 + the noise pair = 5 engine starts, ESTIMATE ~45 min (not measured).
# A hand plan can be given in $D/dualmode/plans.txt (lines NAME=LAYERS, e.g. hyb-x=0-7,40): it replaces the generated ones.
# Result classes (gate_summary of the token-forcing gate): PASS = no loss beyond noise on mismatch rate and events; REJECT = lossy; the hybrid's value = freed GiB at that class.  nll_gap / ppl_ratio from layer_sens.py analyze.
# Disk: links only; floor 25 GB.
. /home/dan/clone-of-d/pancake-box/leads-test/env-p24.sh || exit 1
. $D/dualmode/dm_common.sh || exit 1
. $D/dualmode/dm_build_packs.sh || exit 1
mkdir -p "$R/dmhyb-engine"
O=$R/dmhyb; mkdir -p "$O"
SET=$R/dmacc-set.filled.json; SENS=$R/dmsens-sens.json
need_real dmhyb "$MQ20"; need_real dmhyb "$MIQ3"
[ -f "$SET" ] && [ -f "$SENS" ] || fin dmhyb 2 "no $SET or $SENS (stages dmacc, dmsens first)"
need_disk dmhyb
need_quiet dmhyb
export CAP=58G
unset STRATA_RAM_KEEP_GIB
EXPL=""; : > "$O/arm-layers.txt"      # AUDIT3: NAME=LAYERS of every arm, read back for the analysis (the old '--arm NAME:' with EMPTY layers lost the layer sets)
if [ -f "$G/plans.txt" ]; then
  while IFS= read -r ln; do case "$ln" in ''|'#'*) ;; *) EXPL="$EXPL --explicit $ln"; echo "$ln" >> "$O/arm-layers.txt";; esac; done < "$G/plans.txt"
else
  for gib in 4 8 12; do
    $ABTEST_PYTHON "$G/layer_sens.py" downgrade --sens "$SENS" --ref-table "$DATA/packs/iq3_s/native_experts.txt" --low-table "$DATA/packs/q2_0/native_experts.txt" --budget-gib $gib > "$O/plan-dn$gib.json" 2>&1 || fin dmhyb 2 "planner failed"
    take=$($ABTEST_PYTHON -c "import json,sys; print(json.load(open(sys.argv[1]))['take'])" "$O/plan-dn$gib.json") || fin dmhyb 2 "no plan"
    [ -n "$take" ] || fin dmhyb 2 "empty plan for $gib GiB"
    EXPL="$EXPL --explicit hyb-dn$gib=$take"; echo "hyb-dn$gib=$take" >> "$O/arm-layers.txt"
  done
fi
$ABTEST_PYTHON "$G/layer_sens.py" arms --template "$G/dm-acc-spec.json" --template-arm ref --ref-name iq3 --low-name q20 \
  --src iq3 "$DATA/packs/iq3_s" "$MIQ3" --src q20 "$DATA/packs/q2_0" "$MQ20" --data "$DATA" --hybrid-tool "$G/hybrid_pack.py" $EXPL \
  --out-spec "$O/spec.json" --out-script "$O/build.sh" > "$R/dmhyb.arms.txt" 2>&1 || { cat "$R/dmhyb.arms.txt"; fin dmhyb 2 "arms generation failed"; }
cat "$R/dmhyb.arms.txt"
build_packs "$O/build.sh" || fin dmhyb 2 "a hybrid pack failed to build"
$ABTEST_PYTHON tools/pancake/quality_gate.py "$O/spec.json" --out "$O/gate" --set "$SET" --near-tie --dry-run > "$R/dmhyb.dry.txt" 2>&1 || { cat "$R/dmhyb.dry.txt"; fin dmhyb 2 "dry run failed"; }
timeout -k 100 14400 $ABTEST_PYTHON tools/pancake/quality_gate.py "$O/spec.json" --out "$O/gate" --set "$SET" --near-tie > "$R/dmhyb.stdout" 2>&1
rc=$?
ARMS=""
for t in $($ABTEST_PYTHON -c "import json,sys; print(' '.join(a for a in json.load(open(sys.argv[1]))['arms'] if a!='ref'))" "$O/spec.json"); do
  ls_=$(grep "^$t=" "$O/arm-layers.txt" | head -1 | cut -d= -f2-)
  [ -f "$O/gate/$t.tsv" ] && ARMS="$ARMS --arm $t:$ls_"
  [ -f "$O/gate/$t.verdict.txt" ] && cp "$O/gate/$t.verdict.txt" "$R/dmhyb-$t.verdict.txt"
done
[ -n "$ARMS" ] && $ABTEST_PYTHON "$G/layer_sens.py" analyze --out "$O/gate" --ref-a "$O/gate/ref-a.tsv" --ref-b "$O/gate/ref-b.tsv" $ARMS > "$R/dmhyb-summary.txt" 2>&1
cat "$R/dmhyb-summary.txt" 2>/dev/null
fin dmhyb $rc "quality gate rc; verdicts results/dmhyb-*.verdict.txt, numbers results/dmhyb-summary.txt"
