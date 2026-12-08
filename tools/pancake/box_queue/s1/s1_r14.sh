#!/bin/sh
# s1_r14.sh [--check]  (stage s1-r14) - R14: park / restore exchanged in blocks, --conversation-cache-swap-block-mib 64, on the multi-turn replay (spec 1611: arms base, plus-swap-block-64,
# base-m1, plus-swap-block-64-r, 2 reps A B B A = 8 server starts; STRATA_CACHE_STATS=1 on every arm so park / restore carry MB, ms and GB/s).  PC-written 2026-12-04, NOT RUN, NOT queued.
# ONE binary build-d24 (the spec check refuses anything else), env-d24.sh (cwd d24wt: the replay tool of that tree).  ESTIMATE 28-32 min (8 starts at about 3.5 min; the replay plan is 29 requests, about 3 min per arm: spec 502 note).
# Results: $R/s1r14/ (replay.jsonl, runs.jsonl, summary.json, per-run logs), $R/s1r14.{stdout,rc,exe.sha1}, $R/s1r14-summary.txt (s1_r14sum.py).  Last line S1_DONE label=s1r14 rc=N proof=ok|PROBLEM exe=same|CHANGED.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/s1_common.sh"
LABEL=s1r14; MODE=${1:-}; SPECN=1611-s1-r14-swap-block; EXE=$D/build-d24/strata
[ -f "$D/env-d24.sh" ] || s1_fail "$LABEL" 2 "missing $D/env-d24.sh"
set +u; . "$D/env-d24.sh" || exit 1; set -u
PY=${ABTEST_PYTHON:-python3}
[ -x "$EXE" ] || s1_fail "$LABEL" 2 "missing executable $EXE"
[ -f "$W/specs/$SPECN.json" ] && [ -f "$W/cfg/$LABEL.json" ] && [ -f "$W/s1_r14sum.py" ] && [ -f "$W/s1_spec.py" ] || s1_fail "$LABEL" 2 "missing spec / cfg / s1_r14sum.py / s1_spec.py under $W"
[ -f tools/pancake/replay_turns.py ] || s1_fail "$LABEL" 2 "no replay tool in $(pwd)"
need_free "$LABEL" "$NVME"
for f in "$DATA/models/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf"; do [ -f "$f" ] && [ ! -L "$f" ] || s1_fail "$LABEL" 2 "IQ2_XS shard missing or a symlink to the HDD"; done
$PY "$W/s1_spec.py" "$W/specs/$SPECN.json" "$W/cfg/$LABEL.json" "$EXE" || s1_fail "$LABEL" 2 "spec check failed: nothing started"
if [ "$MODE" = "--check" ]; then echo "check ok. spec $SPECN, exe $EXE, command: replay $LABEL $SPECN (cwd $(pwd))"; exit 0; fi
[ ! -e "$R/$LABEL" ] || s1_fail "$LABEL" 2 "$R/$LABEL already exists (never overwritten: move it away by hand)"
cp "$W/specs/$SPECN.json" bench/specs/ || s1_fail "$LABEL" 2 "cannot copy the spec"
sha1sum "$EXE" > "$R/$LABEL.exe.sha1" 2>&1
set +u; replay "$LABEL" "$SPECN"; rc=$?; set -u
echo $rc > "$R/$LABEL.rc"
sha1sum "$EXE" >> "$R/$LABEL.exe.sha1" 2>&1
EXEST=same; [ "$(cut -d' ' -f1 "$R/$LABEL.exe.sha1" | sort -u | wc -l)" = 1 ] || EXEST=CHANGED
$PY "$W/s1_r14sum.py" "$R/$LABEL" "$R/$LABEL-summary.txt" >> "$R/$LABEL.stdout" 2>&1
PROOF=ok; grep -q "S1 PROOF PROBLEM" "$R/$LABEL-summary.txt" 2>/dev/null && PROOF=PROBLEM
[ -s "$R/$LABEL-summary.txt" ] || PROOF=PROBLEM
echo "S1_DONE label=$LABEL rc=$rc proof=$PROOF exe=$EXEST" | tee -a "$R/$LABEL.stdout"
exit $rc
