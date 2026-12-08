#!/bin/sh
# dm_sens.sh (stage dmsens): per-layer SENSITIVITY by hybrid packs (IQ3_S reference, groups of layers taken from the Q2_0 pack).  Prepared on the PC 2026-12-03, NOT RUN, NOT queued.
# Needs: stage dmacc done (results/dmacc-set.filled.json = the IQ3_S-written text; reused so the text is identical), $D/dualmode/{dm_common.sh,dm_build_packs.sh,dm-acc-spec.json,hybrid_pack.py,layer_sens.py,accept_model.py},
# the Q2_0 and IQ3_S shards REAL files, the packs $DATA/packs/{iq3_s,q2_0}.   DM_GROUP=4 (default) -> 12 arms; DM_GROUP=2 -> 24; DM_LAYERS=a-b,c restricts the layers (round 2: single layers of the top groups).
# Engine starts: ref-a, ref-b + one per arm = 14 (groups of 4).  ESTIMATE (not measured): ~9 min per start = 2.1 h; groups of 2: 26 starts = 3.9 h; single layers 48 + 2 = 7.5 h.
# Disk: packs are links (0 B), TSVs/logs < 300 MB, spill capped 2048 MiB per start; floor 25 GB free.  Results: results/dmsens*, results/dmsens-sens.json (the per-layer damage table).
. /home/dan/clone-of-d/pancake-box/leads-test/env-p24.sh || exit 1
. $D/dualmode/dm_common.sh || exit 1
. $D/dualmode/dm_build_packs.sh || exit 1
mkdir -p "$R/dmsens-engine"
O=$R/dmsens; mkdir -p "$O"
GROUP=${DM_GROUP:-4}; TAG=${DM_TAG:-dmsens}
SET=$R/dmacc-set.filled.json
need_real dmsens "$MQ20"; need_real dmsens "$MIQ3"
[ -f "$SET" ] || fin dmsens 2 "no $SET (stage dmacc first)"
for f in dm_common.sh dm_build_packs.sh dm-acc-spec.json hybrid_pack.py layer_sens.py accept_model.py; do [ -f "$G/$f" ] || fin dmsens 2 "no $G/$f"; done
[ -d "$DATA/packs/iq3_s" ] && [ -d "$DATA/packs/q2_0" ] || fin dmsens 2 "packs iq3_s / q2_0 missing"
need_disk dmsens
need_quiet dmsens
export CAP=58G
unset STRATA_RAM_KEEP_GIB
LAY=""; [ -n "${DM_LAYERS:-}" ] && LAY="--layers $DM_LAYERS"
$ABTEST_PYTHON "$G/layer_sens.py" arms --template "$G/dm-acc-spec.json" --template-arm ref --group "$GROUP" --n-layers 48 $LAY --ref-name iq3 --low-name q20 \
  --src iq3 "$DATA/packs/iq3_s" "$MIQ3" --src q20 "$DATA/packs/q2_0" "$MQ20" --data "$DATA" --hybrid-tool "$G/hybrid_pack.py" --tag "$TAG" \
  --out-spec "$O/spec.json" --out-script "$O/build.sh" > "$R/dmsens.arms.txt" 2>&1 || { cat "$R/dmsens.arms.txt"; fin dmsens 2 "arms generation failed"; }
cat "$R/dmsens.arms.txt"
build_packs "$O/build.sh" || fin dmsens 2 "a hybrid pack failed to build (results/dmbuild.*.txt)"
for t in $($ABTEST_PYTHON -c "import json,sys; print(' '.join(a for a in json.load(open(sys.argv[1]))['arms'] if a!='ref'))" "$O/spec.json"); do
  $ABTEST_PYTHON "$G/hybrid_pack.py" verify "$DATA/packs/$t" --models-dir "$DATA/models/$t" | tail -1 | grep -q "VERIFY OK" || fin dmsens 2 "verify failed for $t"
done
$ABTEST_PYTHON tools/pancake/quality_gate.py "$O/spec.json" --out "$O/gate" --set "$SET" --near-tie --dry-run > "$R/dmsens.dry.txt" 2>&1 || { cat "$R/dmsens.dry.txt"; fin dmsens 2 "dry run of the plan failed"; }
timeout -k 100 36000 $ABTEST_PYTHON tools/pancake/quality_gate.py "$O/spec.json" --out "$O/gate" --set "$SET" --near-tie > "$R/dmsens.stdout" 2>&1
rc=$?
ARMS=""
for t in $($ABTEST_PYTHON -c "import json,sys; print(' '.join(a for a in json.load(open(sys.argv[1]))['arms'] if a!='ref'))" "$O/spec.json"); do
  ls_=$(echo "$t" | sed -e "s/^${TAG}-L//" -e 's/_/,/g')
  [ -f "$O/gate/$t.tsv" ] && ARMS="$ARMS --arm $t:$ls_"
done
if [ -f "$O/gate/ref-a.tsv" ] && [ -f "$O/gate/ref-b.tsv" ] && [ -n "$ARMS" ]; then
  $ABTEST_PYTHON "$G/layer_sens.py" analyze --out "$O/gate" --ref-a "$O/gate/ref-a.tsv" --ref-b "$O/gate/ref-b.tsv" $ARMS --json "$R/dmsens-sens.json" > "$R/dmsens-summary.txt" 2>&1
  cat "$R/dmsens-summary.txt"
else
  echo "no usable scoring (see $R/dmsens.stdout)" > "$R/dmsens-summary.txt"
fi
fin dmsens $rc "quality gate rc; table in results/dmsens-summary.txt, per-layer json results/dmsens-sens.json"
