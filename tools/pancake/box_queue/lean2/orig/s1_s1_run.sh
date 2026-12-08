#!/bin/sh
# s1_run.sh LABEL [--check]  - ONE stage-1 SCREEN (speed only, <= 45 min) of the abtest family.  PC-written 2026-12-04, NOT RUN, NOT queued.
# LABEL -> spec / env file / binary (table below).  Convention of the packages that ran OK (tailgate, wbg, inkcombo): guards first (exe, spec, tools, disk floor, pack files real, never overwrite),
# spec check (s1_spec.py: one binary per stage, every switch name is in the binary), exe sha1 before AND after, the harness screen, then s1_sum.py = summary + PROOF + void-run guards.
# Results: $R/LABEL.{jsonl,stdout,rc,exe.sha1}, $R/LABEL-summary.txt, engine logs $R/LABEL/<arm>-r<rep>-a<attempt>.engine.log.   Last line: S1_DONE label=LABEL rc=N proof=ok|PROBLEM exe=same|CHANGED
# rc: 0 = the run finished (read proof= : a PROBLEM means an arm was INERT / void, not a result); 2 = refused (nothing started); 3 = disk floor; run rc otherwise.
# --check: guards + spec check + the command line; starts nothing (also used by the stub dry-run under sh -u).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/s1_common.sh"
LABEL=${1:-}; MODE=${2:-}
case "$LABEL" in
  s1q36fl)   SPECN=1600-s1-q36-flags;             ENVF=env-d24.sh;     EXEB=build-d24;     KIND=q36; RUNNER=screenp; PMIN=200;;
  s1q36res)  SPECN=1601-s1-q36-resident;          ENVF=env-d24.sh;     EXEB=build-d24;     KIND=q36; RUNNER=screenp; PMIN=200;;
  s1r9)      SPECN=1603-s1-r9-suffix-lookup;      ENVF=env-d24.sh;     EXEB=build-d24;     KIND=iq2; RUNNER=screen;  PMIN=0;;
  s1recqsa)  SPECN=1604-s1-rec-qsa-split-grid;    ENVF=env-d24.sh;     EXEB=build-d24;     KIND=iq2; RUNNER=screen;  PMIN=0;;
  s1record)  SPECN=1605-s1-rec-order-small;       ENVF=env-d24.sh;     EXEB=build-d24;     KIND=iq2; RUNNER=screen;  PMIN=0;;
  s1recscan) SPECN=1606-s1-rec-verify-shared-scan; ENVF=env-d24.sh;    EXEB=build-d24;     KIND=iq2; RUNNER=screen;  PMIN=0;;
  s1reccopy) SPECN=1607-s1-rec-copy-batch-102;    ENVF=env-hl102d.sh;  EXEB=build-d24-102; KIND=iq2; RUNNER=screen;  PMIN=0;;
  s1pwrA1|s1pwrB1|s1pwrB2|s1pwrA2) SPECN=1602-s1-pwr-stack;  ENVF=env-d24.sh;     EXEB=build-d24;     KIND=iq2; RUNNER=screen;  PMIN=0;;   # called by s1_pwr.sh only
  s1ecapmr)  SPECN=1608-s1-ecap-minrows;          ENVF=env-d24.sh;     EXEB=build-d24;     KIND=iq2; RUNNER=screen;  PMIN=0;;
  s1swapclk) SPECN=1609-s1-swap-budget-clock;     ENVF=env-d24.sh;     EXEB=build-d24;     KIND=iq2; RUNNER=screen;  PMIN=0;;
  s1combine) SPECN=1610-s1-combine-cpu;           ENVF=env-d24.sh;     EXEB=build-d24;     KIND=iq2; RUNNER=screen;  PMIN=0;;
  *) echo "usage: $0 s1q36fl|s1q36res|s1r9|s1recqsa|s1record|s1recscan|s1reccopy|s1ecapmr|s1swapclk|s1combine [--check]  (s1pwr* are run by s1_pwr.sh)"; exit 2;;
esac
EXE=$D/$EXEB/strata
[ -f "$D/$ENVF" ] || s1_fail "$LABEL" 2 "missing env file $D/$ENVF"
set +u; . "$D/$ENVF" || exit 1; set -u          # cd to the worktree (d24wt), ABTEST_PYTHON, rocm env, screen() / screenp()
PY=${ABTEST_PYTHON:-python3}
SCREENP=$D/mrgwt/bench/results/2026-12-02-arch/screenp.sh
[ -x "$EXE" ] || s1_fail "$LABEL" 2 "missing executable $EXE"
[ -f "$W/specs/$SPECN.json" ] && [ -f "$W/cfg/$LABEL.json" ] && [ -f "$W/s1_sum.py" ] && [ -f "$W/s1_spec.py" ] || s1_fail "$LABEL" 2 "missing $W/specs/$SPECN.json, cfg/$LABEL.json, s1_sum.py or s1_spec.py (install the package first)"
[ -f tools/pancake/abtest.py ] && [ -f "$SCREENP" ] || s1_fail "$LABEL" 2 "no screen tool in $(pwd) or no $SCREENP"
need_free "$LABEL" "$NVME"
if [ "$KIND" = iq2 ]; then
  for f in "$DATA/models/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf" "$DATA/models/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00002-of-00002.gguf"; do
    [ -f "$f" ] && [ ! -L "$f" ] || s1_fail "$LABEL" 2 "IQ2_XS shard $f missing or a symlink to the HDD"
  done
  [ -d "$DATA/packs/iq2_xs" ] || s1_fail "$LABEL" 2 "pack dir $DATA/packs/iq2_xs missing"
  [ -f "configs/pancake/flashnext-iq2_xs-v0223-stock-hip.json" ] || s1_fail "$LABEL" 2 "preset flashnext-iq2_xs-v0223-stock-hip.json missing in $(pwd)"
else
  # q36: the preset of the tfa prep is installed into THIS worktree (d24wt) by copy (own file; refuses when a different file with that name exists) and the GGUF pin is checked (tfa_q36prep.sh text)
  PRE=qwen36-ud-q4_k_xl-q36-box.json; G=/home/dan/clone-of-d/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
  [ -f "$D/tfa/$PRE" ] || s1_fail "$LABEL" 2 "missing $D/tfa/$PRE (the tfa-q36q4 preset)"
  mkdir -p configs/pancake || s1_fail "$LABEL" 2 "no configs/pancake in $(pwd)"
  if [ -f "configs/pancake/$PRE" ] && ! cmp -s "$D/tfa/$PRE" "configs/pancake/$PRE"; then s1_fail "$LABEL" 2 "a different $PRE already exists in $(pwd)/configs/pancake: not overwritten"; fi
  [ "$MODE" = "--check" ] || cp "$D/tfa/$PRE" "configs/pancake/$PRE" || s1_fail "$LABEL" 2 "preset copy failed"
  [ -f "$G" ] || s1_fail "$LABEL" 2 "missing GGUF $G"
  sz=$(stat -c %s "$G" 2>/dev/null); [ "$sz" = 22853663008 ] || s1_fail "$LABEL" 4 "GGUF size $sz != 22853663008"
  grep -q 55983c5a75a1ab969824077b3bb3de4146e82a9234072b48ad4e8f92ad3fe9f1 "$G.done" 2>/dev/null || s1_fail "$LABEL" 4 "$G.done does not carry the pinned sha256"
  [ -f "$DATA/packs/qwen36-ud-q4_k_xl/tokenizer/vocab.json" ] || s1_fail "$LABEL" 2 "no qwen36 tokenizer dir"
  n=$(grep -a -c "strata-q36" "$EXE" 2>/dev/null); [ "${n:-0}" -ge 1 ] || s1_fail "$LABEL" 2 "$EXE has no q36 engine path"
fi
$PY "$W/s1_spec.py" "$W/specs/$SPECN.json" "$W/cfg/$LABEL.json" "$EXE" || s1_fail "$LABEL" 2 "spec check failed (see above): nothing started"
if [ "$RUNNER" = screenp ]; then CMDTXT="screenp $LABEL $SPECN $PMIN"; else CMDTXT="screen $LABEL $SPECN"; fi
if [ "$MODE" = "--check" ]; then echo "check ok. spec $SPECN, exe $EXE, command: $CMDTXT (cwd $(pwd))"; exit 0; fi
if [ -s "$R/$LABEL.jsonl" ]; then s1_fail "$LABEL" 2 "$R/$LABEL.jsonl already has content (never overwritten: move it away by hand)"; fi
cp "$W/specs/$SPECN.json" bench/specs/ || s1_fail "$LABEL" 2 "cannot copy the spec into $(pwd)/bench/specs"
sha1sum "$EXE" > "$R/$LABEL.exe.sha1" 2>&1
if [ "$RUNNER" = screenp ]; then set +u; . "$SCREENP"; screenp "$LABEL" "$SPECN" "$PMIN"; rc=$?; set -u
else set +u; screen "$LABEL" "$SPECN"; rc=$?; set -u; fi
echo $rc > "$R/$LABEL.rc"
sha1sum "$EXE" >> "$R/$LABEL.exe.sha1" 2>&1
EXEST=same; [ "$(cut -d' ' -f1 "$R/$LABEL.exe.sha1" | sort -u | wc -l)" = 1 ] || EXEST=CHANGED
$PY "$W/s1_sum.py" "$R/$LABEL.jsonl" "$R/$LABEL" "$W/cfg/$LABEL.json" "$R/$LABEL-summary.txt" "$W/specs/$SPECN.json" >> "$R/$LABEL.stdout" 2>&1
PROOF=ok; grep -q "S1 PROOF PROBLEM" "$R/$LABEL-summary.txt" 2>/dev/null && PROOF=PROBLEM
[ -s "$R/$LABEL-summary.txt" ] || PROOF=PROBLEM
echo "S1_DONE label=$LABEL rc=$rc proof=$PROOF exe=$EXEST" | tee -a "$R/$LABEL.stdout"
exit $rc
