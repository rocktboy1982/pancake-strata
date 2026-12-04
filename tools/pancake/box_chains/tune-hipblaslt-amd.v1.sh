#!/bin/sh
# tune-hipblaslt-amd.v1.sh - T4 of the hipBLASLt program: run the EXTENDED tuner (all algorithms, AMD-like timing, margin, census).  Box job, idle box only, NOT RUN yet.
# tune-hipblaslt.v1.sh (the legacy recipe) is untouched.  Parameters (environment):
#   STAGE       a = exploration "hltune-a": the table's shapes at T 8192 and 32768, --all-algos, workspace cap 128 MiB, --measure amd; writes NO table for the engine
#               b = "hltune-b": EVERY row of SRC_TABLE (73 cases at their own T), --measure amd, --prev-table SRC_TABLE, --min-margin-pct $MARGIN; the table written is a candidate only
#   ROCM        ROCm tree the table is made FOR (default /opt/rocm/core-10.2: the 100500 table);  BUILD  build dir that holds tune_hipblaslt built with that ROCM (it is NOT built here)
#   OUT         output dir (default $LT/tune-t4-<stage>);  EXPECT_VER  hipBLASLt version the header must carry (default 100500)
#   SRC_TABLE   the shipped table whose shapes are used (and the incumbent of stage b)
#   MARGIN      stage b: --min-margin-pct (default 3: a row changes only when the winner is more than 3% faster, decision gate G4)
#   WS_MIB / ENGINE_WS_MIB   search cap (default 128 for a, 32 for b) / the engine's real workspace (32)
# Time: NOT MEASURED; ESTIMATE a 8-20 min, b 15-35 min (the tuner prints phase_times at the end).  Output compared with the shipped table by tune_compare.py (same folder).
# Run:   sh ./tune-hipblaslt-amd.v1.sh       e.g.   STAGE=b ROCM=/opt/rocm/core-10.2 BUILD=$LT/build-prefill-r102 sh ./tune-hipblaslt-amd.v1.sh
# Writes only into $OUT.  Ends with TUNE_T4_DONE (or ERROR ...).
LT=${LT:-/home/dan/clone-of-d/pancake-box/leads-test}
STAGE=${STAGE:-a}
ROCM=${ROCM:-/opt/rocm/core-10.2}
BUILD=${BUILD:-$LT/build-prefill-r102}
OUT=${OUT:-$LT/tune-t4-$STAGE}
EXPECT_VER=${EXPECT_VER:-100500}
MARGIN=${MARGIN:-3}
ENGINE_WS_MIB=${ENGINE_WS_MIB:-32}
HERE=$(cd "$(dirname "$0")" && pwd)
# default = the box-tuned 73-row table of the 10.2 run when it is there (tune-hipblaslt.v1.sh MODE full wrote it to $LT/tune102), else the 34-row repo table
SRC_TABLE=${SRC_TABLE:-$LT/tune102/gfx1100-hipblaslt-100500.txt}
[ -f "$SRC_TABLE" ] || SRC_TABLE=$HERE/../../../terminal/tools/hip/gfx1100-hipblaslt-100500.txt
fail() { echo "ERROR tune-hipblaslt-amd: $*"; exit 2; }
case "$STAGE" in a) WS_MIB=${WS_MIB:-128};; b) WS_MIB=${WS_MIB:-32};; *) fail "STAGE must be a or b";; esac
[ -f "$SRC_TABLE" ] || fail "no table at $SRC_TABLE"
[ -d "$ROCM/lib" ] || fail "no ROCm tree at $ROCM"
if pgrep -f "[n]inja|[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[c]test|[t]une_hipblaslt|[r]ocprof" >/dev/null 2>&1; then fail "the box is busy: not starting"; fi
TUNE=$BUILD/tune_hipblaslt
[ -x "$TUNE" ] || fail "no $TUNE (build it first with ROCM=$ROCM; the T4 options need the build of this branch)"
"$TUNE" --help 2>&1 | grep -q -- "--measure" || fail "$TUNE has no --measure option: built from a tree without T4"
mkdir -p "$OUT" || fail "cannot create $OUT"
# cases: --case dtype,T,N,K,ldy ; table row = dtype N K ldy T solution
if [ "$STAGE" = "a" ]; then
  awk 'NR>2 && NF>=6 && $5==8192 && $2>1 { for (t=8192; t<=32768; t*=4) print "--case " $1 "," t "," $2 "," $3 "," $4 }' "$SRC_TABLE" | sort -u > "$OUT/cases.txt"
else
  awk 'NR>2 && NF>=6 { print "--case " $1 "," $5 "," $2 "," $3 "," $4 }' "$SRC_TABLE" | sort -u > "$OUT/cases.txt"
fi
NC=$(wc -l < "$OUT/cases.txt")
[ "$NC" -gt 0 ] || fail "no cases made from $SRC_TABLE"
echo "tune-hipblaslt-amd: STAGE=$STAGE ROCM=$ROCM cases=$NC ws=${WS_MIB}MiB engine_ws=${ENGINE_WS_MIB}MiB out=$OUT"
export LD_LIBRARY_PATH="$ROCM/lib:$LD_LIBRARY_PATH" HIP_VISIBLE_DEVICES=0
RAW=$OUT/raw-$(date +%H%M%S).txt
START=$(date +%s)
if [ "$STAGE" = "a" ]; then
  # shellcheck disable=SC2046
  "$TUNE" $(tr '\n' ' ' < "$OUT/cases.txt") --all-algos --workspace-mib "$WS_MIB" --engine-ws-mib "$ENGINE_WS_MIB" --measure amd --tuning-out "$RAW" > "$OUT/tune.log" 2>&1 || fail "tuner failed (tail of $OUT/tune.log): $(tail -3 "$OUT/tune.log" | tr '\n' ' ')"
else
  # shellcheck disable=SC2046
  "$TUNE" $(tr '\n' ' ' < "$OUT/cases.txt") --workspace-mib "$WS_MIB" --engine-ws-mib "$ENGINE_WS_MIB" --measure amd --prev-table "$SRC_TABLE" --min-margin-pct "$MARGIN" --tuning-out "$RAW" > "$OUT/tune.log" 2>&1 || fail "tuner failed (tail of $OUT/tune.log): $(tail -3 "$OUT/tune.log" | tr '\n' ' ')"
fi
echo "tune-hipblaslt-amd: tuned in $(( $(date +%s) - START )) s"
tail -3 "$OUT/tune.log"
HDR=$(sed -n '2p' "$RAW")
VER=$(echo "$HDR" | awk '{print $3}')
[ "$VER" = "$EXPECT_VER" ] || fail "the table header says version $VER, expected $EXPECT_VER (wrong ROCM / BUILD pair?)"
mv "$RAW" "$OUT/candidate-table.txt" || fail "cannot name the candidate table"
echo "tune-hipblaslt-amd: $(awk '!/^#/ && NF>=6 && NR>2' "$OUT/candidate-table.txt" | wc -l) rows in $OUT/candidate-table.txt (a CANDIDATE: compare with tune_compare.py; nothing is installed)"
echo "TUNE_T4_DONE"
