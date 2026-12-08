#!/bin/sh
# av_ppl.v1.sh - A-N perplexity gate (stage avppl).  Prepared on the PC 2026-12-03, NOT RUN.
# Needs on the box (coordinator copies): $D/avlead/{av_ppl.v1.sh,specs/1410-av-ppl-gate.json}, the branch av-leads files in the tree p24wt
# (tools/pancake/ppl_gate.py, tools/pancake/box_chains/av_ppl_run.py; terminal/tools/force_check.py and tools/pancake/capped.sh already there) and the corpora
# $D/avlead/corpora/{en,fr,code}/ (public-domain / permissive text, >= ~140 KB English, ~160 KB French, ~110 KB code each so that 8 x 4096 tokens fit; NEVER committed).
# AV_MODE=packs (default first run: 4 starts ~72 min ESTIMATE) | arms (4 starts ~72 min) | all (~2.4 h).  AV_ENV / AV_PY / AV_CORPORA override paths for a dry run.
# Disk: ~10 MB per scored arm (TSV, 98k lines) + corpora ~1 MB; no model files added.  Results: $D/results/avppl/ , summary $D/results/avppl.stdout
AV_ENV=${AV_ENV:-/home/dan/clone-of-d/pancake-box/leads-test/env-p24.sh}
. "$AV_ENV" || exit 1                      # D, cd $D/p24wt, rocm env, ABTEST_PYTHON
AV=$D/avlead; R=$D/results; O=$R/avppl
AV_PY=${AV_PY:-$ABTEST_PYTHON}
AV_CORPORA=${AV_CORPORA:-$AV/corpora}
AV_MODE=${AV_MODE:-packs}
AV_DRY=${AV_DRY:-}
mkdir -p "$O" || exit 1
for c in en fr code; do
  [ -d "$AV_CORPORA/$c" ] || { echo "missing corpus dir $AV_CORPORA/$c" > "$R/avppl.stdout"; echo 2 > "$R/avppl.rc"; exit 2; }
done
[ -f "$AV/specs/1410-av-ppl-gate.json" ] || { echo "missing spec 1410" > "$R/avppl.stdout"; echo 2 > "$R/avppl.rc"; exit 2; }
g=$(df -BG --output=avail "$D" | tail -1 | tr -dc '0-9')
[ "${g:-0}" -ge 25 ] || { echo "free disk ${g:-?} GiB below the 25 GiB floor" > "$R/avppl.stdout"; echo 2 > "$R/avppl.rc"; exit 2; }
export CAP=58G
timeout -k 100 14400 "$AV_PY" tools/pancake/box_chains/av_ppl_run.py --spec "$AV/specs/1410-av-ppl-gate.json" --corpora "$AV_CORPORA" --out "$O" --mode "$AV_MODE" $AV_DRY > "$R/avppl.stdout" 2>&1
rc=$?
echo $rc > "$R/avppl.rc"
echo "AVPPL_DONE rc=$rc mode=$AV_MODE" >> "$R/avppl.stdout"
exit $rc
