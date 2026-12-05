#!/bin/sh
# pf_noise.sh PACK SPEC [--check]      stage pfnoise-PACK      PC-written 2026-12-05, NOT RUN on the box.  Gate words live only in this file, never in a stage line.
# THE NOISE-FLOOR STAGE: one base-vs-base measurement per pack per day = TWO engine starts of the SAME binary / env, K=6 passes each (tier confirm --block 6 --reps 6: the harness runs
# max(2, ceil(6/6)) = 2 starts of the single arm).  Result: results/noise-floor.json (pf_noise.py add): per case the start-to-start delta %, the pass SD %, the pass-0 bias.
# Every lean screen verdict (pf_verdict.py) reads it: a PROMOTE needs gain > max(0.2%, 2 x floor).  Idempotent per pack and day (SKIP when today's entry exists; PF_NOISE_FORCE=1 redoes it).
# SPEC = the screen's own spec JSON (its first non-warmup arm is the base that is measured; same exe / env / args / cases).  Cost (ESTIMATE): 2 x (S + K x pass) = about 8-12 minutes on the
#   Flash-Next stacks, about 5 minutes on the Qwen3.6 packs (S and pass times: lean_cost.txt), once per pack per day.
# Steps: guards (spec, tree, disk floor, box not busy) -> noise spec (pf_lean.py noisespec) -> the exact harness argument list is checked with the harness's own parser (pf_harness_args.py; refuse rc 2)
#   -> pf_preread.sh of the spec's packs -> harness under `timeout` -> pf_noise.py add.   --check: everything except the preread and the run.
# Env: PF_D (leads-test dir) PF_TREE (harness tree, default $D/dev27wt) PF_ENVF (an env file to source: cd tree, ROCm, ABTEST_PYTHON) PF_PMIN (regime canary floor, default 0) PF_BLOCK (4..6, default 6)
#   PF_CAP_S (default 2400) PF_FLOOR_GIB (default 25) PF_PY (default python3) PF_HERE (dir of the pf_* tools, default this file's dir) PF_NOISE_FORCE PF_NOBUSY (tests)
# rc: 0 ok / skipped | 2 inputs, guards or argument check | 3 disk / busy | 5 abtest failed | 6 no usable floor written.  Last line PFNOISE_DONE pack=P rc=N.
set -u
D=${PF_D:-/home/dan/clone-of-d/pancake-box/leads-test}
HERE=${PF_HERE:-$(cd "$(dirname "$0")" && pwd)}
PY=${PF_PY:-python3}
PACK=${1:-}; SPEC=${2:-}; CHECK=0; [ "${3:-}" = "--check" ] && CHECK=1
[ -n "$PACK" ] && [ -n "$SPEC" ] || { echo "usage: pf_noise.sh PACK SPEC [--check]"; exit 2; }
R=$D/results; NR=$R/nb; mkdir -p "$R" "$NR" 2>/dev/null
STAGE=pfnoise-$PACK
say() { echo "$(date '+%F %T') $*" | tee -a "$NR/$STAGE.log"; }
finish() { echo "$1" > "$R/$STAGE.rc"; say "PFNOISE_DONE pack=$PACK rc=$1"; exit "$1"; }
case "$PACK" in *[!A-Za-z0-9._-]*) say "ERROR PACK must match [A-Za-z0-9._-]+"; finish 2;; esac
K=${PF_BLOCK:-6}; case "$K" in 4|5|6) ;; *) say "ERROR PF_BLOCK must be 4, 5 or 6"; finish 2;; esac
TREE=${PF_TREE:-$D/dev27wt}; PMIN=${PF_PMIN:-0}; CAPS=${PF_CAP_S:-2400}; FLOOR=${PF_FLOOR_GIB:-25}
DAY=$(date +%F); FILE=$R/noise-floor.json
[ -s "$SPEC" ] || { say "ERROR spec $SPEC missing"; finish 2; }
[ -f "$TREE/tools/pancake/abtest.py" ] || { say "ERROR no harness in $TREE"; finish 2; }
for f in pf_lean.py pf_noise.py pf_harness_args.py pf_preread.sh; do [ -f "$HERE/$f" ] || { say "ERROR $HERE/$f missing"; finish 2; }; done
if [ "${PF_NOISE_FORCE:-0}" != 1 ] && "$PY" "$HERE/pf_noise.py" has "$PACK" --file "$FILE"; then say "SKIP: noise floor of pack $PACK for $DAY exists in $FILE (PF_NOISE_FORCE=1 redoes it)"; echo "PFNOISE_DONE pack=$PACK rc=0 skipped=1"; exit 0; fi
free=$(df -BG --output=avail "$D" 2>/dev/null | tail -1 | tr -dc 0-9); [ "${free:-0}" -ge "$FLOOR" ] || { say "ERROR free space ${free:-?} GiB < floor $FLOOR GiB"; finish 3; }
if [ "${PF_NOBUSY:-0}" != 1 ] && [ $CHECK = 0 ]; then pgrep -f "[a]btest.py|[s]erve/server.py|[q]uality_gate.py|[r]eplay_turns.py" >/dev/null 2>&1 && { say "ERROR box busy (a measured job runs)"; finish 3; }; fi
mkdir -p "$R/pf-noise-spec"; NSPEC=$R/pf-noise-spec/pf-noise-$PACK.json
"$PY" "$HERE/pf_lean.py" noisespec "$SPEC" "$NSPEC" --block "$K" >> "$NR/$STAGE.log" 2>&1 || { say "ERROR noise spec"; finish 2; }
ARGS="--tier confirm --block $K --reps $K --outlier robust --no-early-stop --regime-all --regime-prefill-min $PMIN --regime-retries 2 --regime-pause 10"
OUTJ=$R/pf-noise-$PACK-$DAY.jsonl
"$PY" "$HERE/pf_harness_args.py" --abtest "$TREE/tools/pancake/abtest.py" -- "bench/specs/pf-noise-$PACK.json" $ARGS --out "$OUTJ" > "$NR/$STAGE.args.txt" 2>&1; arc=$?
cat "$NR/$STAGE.args.txt" | tee -a "$NR/$STAGE.log"
[ $arc = 0 ] || { say "ERROR the harness rejects the argument list (see above): nothing started"; finish 2; }
if [ $CHECK = 1 ]; then say "check ok $PACK: $PY tools/pancake/abtest.py bench/specs/pf-noise-$PACK.json $ARGS --out $OUTJ"; echo "PFNOISE_CHECK ok"; exit 0; fi
[ ! -s "$OUTJ" ] || { mv "$OUTJ" "$OUTJ.partial-$(date +%H%M%S)" && say "NOTE moved an existing $OUTJ aside (never deleted)" || { say "ERROR cannot move $OUTJ aside"; finish 2; }; }
PACKS=$("$PY" "$HERE/pf_lean.py" packs "$NSPEC")
# shellcheck disable=SC2086
sh "$HERE/pf_preread.sh" $PACKS >> "$NR/$STAGE.log" 2>&1
set +u; [ -n "${PF_ENVF:-}" ] && [ -f "$PF_ENVF" ] && . "$PF_ENVF"; set -u      # cd tree, ROCm libs, ABTEST_PYTHON ...
RUNPY=${ABTEST_PYTHON:-$PY}
cd "$TREE" || { say "ERROR no tree $TREE"; finish 2; }
cp "$NSPEC" "bench/specs/pf-noise-$PACK.json" || { say "ERROR cannot copy the spec into $TREE/bench/specs"; finish 2; }
# shellcheck disable=SC2086
timeout -k 60 "$CAPS" "$RUNPY" tools/pancake/abtest.py "bench/specs/pf-noise-$PACK.json" $ARGS --out "$OUTJ" > "$R/pf-noise-$PACK-$DAY.stdout" 2>&1; rc=$?
say "harness rc=$rc (124 = the cap of $CAPS s)"
[ -s "$OUTJ" ] || { say "ERROR no jsonl written: see $R/pf-noise-$PACK-$DAY.stdout"; finish 5; }
"$PY" "$HERE/pf_noise.py" add "$OUTJ" "$PACK" --file "$FILE" --day "$DAY" 2>&1 | tee -a "$NR/$STAGE.log"; arc=$?
[ "$arc" = 0 ] || { say "ERROR pf_noise.py add rc=$arc: no floor written"; finish 6; }
[ $rc = 0 ] || [ $rc = 124 ] || finish 5
finish 0
