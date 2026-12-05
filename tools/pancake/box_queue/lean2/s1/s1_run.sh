#!/bin/sh
# s1_run.sh LABEL [--check]  - ONE stage-1 SCREEN (speed only, <= 45 min) of the abtest family.  PC-written 2026-12-04, NOT RUN, NOT queued.
# LABEL -> spec / env file / binary (table below).  Convention of the packages that ran OK (tailgate, wbg, inkcombo): guards first (exe, spec, tools, disk floor, pack files real, never overwrite),
# spec check (s1_spec.py: one binary per stage, every switch name is in the binary), exe sha1 before AND after, the harness screen, then s1_sum.py = summary + PROOF + void-run guards.
# Results: $R/LABEL.{jsonl,stdout,rc,exe.sha1}, $R/LABEL-summary.txt, engine logs $R/LABEL/<arm>-r<rep>-a<attempt>.engine.log.   Last line: S1_DONE label=LABEL rc=N proof=ok|PROBLEM exe=same|CHANGED
# rc: 0 = the run finished (read proof= : a PROBLEM means an arm was INERT / void, not a result); 2 = refused (nothing started); 3 = disk floor; run rc otherwise.
# --check: guards + spec check + the command line; starts nothing (also used by the stub dry-run under sh -u).
# LEAN (owner 2026-12-05, lean2): PREREAD=1 = the Qwen3.6 screens (s1q36fl, s1q36res) run as SCREEN1: no warmup start, no late arm (pf_lean.py spec), the pack read once (pf_preread.sh), the abtest call built by pf_lean.py args and
#   checked with the harness parser, the judged row = the LAST request of each case, verdict by pf_verdict.py against results/noise-floor.json pack s1-q36q4 (seeded by pfseed-s1q36 from the MEASURED identical starts of the old run).
#   Without PREREAD=1 this file behaves byte-for-byte as before (the other s1* stages use it).  LEAN_BLOCK is refused here (screen1 only).  Other labels with PREREAD=1 are refused (rc 2).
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
LEAN=0; PACK=""; PFH=${PF_HERE:-$D/pf}
if [ "${PREREAD:-0}" = 1 ]; then
  case "$LABEL" in s1q36fl|s1q36res) LEAN=1; PACK=s1-q36q4;; *) s1_fail "$LABEL" 2 "PREREAD=1 is wired for s1q36fl / s1q36res only";; esac
  [ "${LEAN_BLOCK:-0}" = 0 ] || s1_fail "$LABEL" 2 "LEAN_BLOCK is not supported by the s1 summary (screen1 only)"
  [ -f "$PFH/pf_lean.py" ] && [ -f "$PFH/pf_preread.sh" ] && [ -f "$PFH/pf_verdict.py" ] && [ -f "$PFH/pf_harness_args.py" ] && [ -f "$PFH/screen_lean.sh" ] || s1_fail "$LABEL" 2 "PREREAD=1 but the pf tools / screen_lean.sh are missing in $PFH"
fi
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
LEANARG=""; [ $LEAN = 1 ] && LEANARG="--lean $PFH"
$PY "$W/s1_spec.py" "$W/specs/$SPECN.json" "$W/cfg/$LABEL.json" "$EXE" $LEANARG || s1_fail "$LABEL" 2 "spec check failed (see above): nothing started"
if [ "$RUNNER" = screenp ]; then CMDTXT="screenp $LABEL $SPECN $PMIN"; else CMDTXT="screen $LABEL $SPECN"; fi
[ $LEAN = 1 ] && CMDTXT="screen_lean $LABEL $SPECN $PMIN $PACK (screen1: no warmup, no late arm; verdict vs pack $PACK)"
if [ "$MODE" = "--check" ]; then
  if [ $LEAN = 1 ]; then   # the lean spec and the exact abtest argument list are built and parsed by the harness's own parser; nothing is started
    LT=$("$PY" "$PFH/pf_lean.py" args --pmin "$PMIN" --retries "${LEAN_RETRIES:-2}") && "$PY" "$PFH/pf_lean.py" spec "$W/specs/$SPECN.json" "$R/$LABEL.leancheck.json" > /dev/null &&       "$PY" "$PFH/pf_harness_args.py" --abtest tools/pancake/abtest.py -- "$R/$LABEL.leancheck.json" $LT --out "$R/$LABEL.jsonl" > /dev/null 2>&1 || s1_fail "$LABEL" 2 "lean check: the harness rejects the lean argument list"
    echo "lean args: $LT"
  fi
  echo "check ok. spec $SPECN, exe $EXE, command: $CMDTXT (cwd $(pwd))"; exit 0
fi
if [ -s "$R/$LABEL.jsonl" ]; then s1_fail "$LABEL" 2 "$R/$LABEL.jsonl already has content (never overwritten: move it away by hand)"; fi
cp "$W/specs/$SPECN.json" bench/specs/ || s1_fail "$LABEL" 2 "cannot copy the spec into $(pwd)/bench/specs"
sha1sum "$EXE" > "$R/$LABEL.exe.sha1" 2>&1
if [ $LEAN = 1 ]; then set +u; . "$PFH/screen_lean.sh"; screen_lean "$LABEL" "$SPECN" "$PMIN" "$PACK"; rc=$?; set -u
elif [ "$RUNNER" = screenp ]; then set +u; . "$SCREENP"; screenp "$LABEL" "$SPECN" "$PMIN"; rc=$?; set -u
else set +u; screen "$LABEL" "$SPECN"; rc=$?; set -u; fi
echo $rc > "$R/$LABEL.rc"
sha1sum "$EXE" >> "$R/$LABEL.exe.sha1" 2>&1
EXEST=same; [ "$(cut -d' ' -f1 "$R/$LABEL.exe.sha1" | sort -u | wc -l)" = 1 ] || EXEST=CHANGED
SUMX=""; [ $LEAN = 1 ] && SUMX="--lean"
$PY "$W/s1_sum.py" "$R/$LABEL.jsonl" "$R/$LABEL" "$W/cfg/$LABEL.json" "$R/$LABEL-summary.txt" "$W/specs/$SPECN.json" $SUMX >> "$R/$LABEL.stdout" 2>&1
[ $LEAN = 1 ] && [ -s "$R/$LABEL.pfverdict.txt" ] && { echo "== LEAN VERDICT (pf_verdict.py, pack $PACK, screen1; PROMOTE needs gain > max(0.2%, 2 x floor) and no case <= -3%)" >> "$R/$LABEL-summary.txt"; cat "$R/$LABEL.pfverdict.txt" >> "$R/$LABEL-summary.txt"; }
PFXLEAN=""; [ $LEAN = 1 ] && PFXLEAN=" lean=screen1"
PROOF=ok; grep -q "S1 PROOF PROBLEM" "$R/$LABEL-summary.txt" 2>/dev/null && PROOF=PROBLEM
[ -s "$R/$LABEL-summary.txt" ] || PROOF=PROBLEM
echo "S1_DONE label=$LABEL rc=$rc proof=$PROOF exe=$EXEST${PFXLEAN:-}" | tee -a "$R/$LABEL.stdout"
exit $rc
