#!/bin/sh
# (copy for the ROCm 10.2 stages of stages-rocm102.txt; for 10.2 run it with SRC_TABLE=<the 100500 table made by tune-hipblaslt.v1.sh MODE=full>: the merge refuses a base table of another version)
# tune615-bf16.sh - hipBLASLt re-tune of the BF16 prompt GEMMs at the REAL chunk sizes (spec 615m arm plus-table-chunk).  Box job, idle box only, NOT RUN.
# Written by the PC prefill-analysis session 2026-12-02 as a trimmed variant of tools/pancake/box_chains/tune-hipblaslt.v1.sh, which it does not replace.
# Why trimmed: the engine's f16 projections with N >= 512 run on the in-house pfg kernels (STRATA_PF_GEMM=1), so hipBLASLt only sees bf16 shapes at T >= 4096
#   (prof1 trace: bf16 N 320 x K 10240, N 512 x K 2560, N 4 x K 10240, N <= 128).  Tuning 15 shapes x 3 buckets (45 cases) spends most of its time on f16 rows nothing reads.
# Why these T: closest() takes the nearest bucket; a cold 64K read is 3 chunks of 21,667 tokens, 32K is 2 x 16,000, 100K is about 4 x 25,000.
# Result: $OUT/gfx1100-hipblaslt-100401.txt = the full 43-row table + the new bf16 rows (hipblaslt_extend.py merge, no base row replaced) ; $OUT/tune.log = the tuner's
#   own numbers (read them with tune615-report.py); ends with TUNE615B_DONE or ERROR.
# Parameters: LT, ROCM (default /opt/rocm/core-10.0), BUILD (default $LT/build-mrg, must have been built with the SAME ROCM), OUT (default $LT/tune615b),
#   EXPECT_VER (default 100401), TOKENS (default 16384,21667,25000,32768), ROOT (repo root of the sync, default two levels above this file's bench/results/<dir>).
LT=${LT:-/home/dan/clone-of-d/pancake-box/leads-test}
ROCM=${ROCM:-/opt/rocm/core-10.0}
BUILD=${BUILD:-$LT/build-mrg}
OUT=${OUT:-$LT/tune615b}
EXPECT_VER=${EXPECT_VER:-100401}
TOKENS=${TOKENS:-16384,21667,25000,32768}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${ROOT:-$(cd "$HERE/../../.." && pwd)}
SRC_TABLE=${SRC_TABLE:-$ROOT/terminal/tools/hip/gfx1100-hipblaslt-100401.txt}
EXTEND=$ROOT/tools/pancake/hipblaslt_extend.py
fail() { echo "ERROR tune615-bf16: $*"; exit 2; }
[ -f "$SRC_TABLE" ] || fail "no table at $SRC_TABLE"
[ -f "$EXTEND" ] || fail "no $EXTEND"
[ -d "$ROCM/lib" ] || fail "no ROCm tree at $ROCM"
if pgrep -f "[n]inja|[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[c]test|[t]une_hipblaslt|[r]ocprof" >/dev/null 2>&1; then fail "the box is busy: not starting"; fi
mkdir -p "$OUT" || fail "cannot create $OUT"
TUNE=$BUILD/tune_hipblaslt
if [ ! -x "$TUNE" ]; then
  [ -f "$BUILD/CMakeCache.txt" ] || fail "no build dir $BUILD"
  PATH="$ROCM/bin:$PATH" cmake --build "$BUILD" --target tune_hipblaslt > "$OUT/build-tune.log" 2>&1 || fail "tune_hipblaslt did not build (see $OUT/build-tune.log)"
fi
[ -x "$TUNE" ] || fail "no $TUNE"
# cases: every bf16 shape that has a T 8192 row in the table (N > 1 as in v1), at each TOKENS value
awk -v toks="$TOKENS" 'BEGIN{n=split(toks,tk,",")} NR>2 && NF>=6 && $1=="bf16" && $5==8192 && $2>1 { for(i=1;i<=n;i++) c["bf16,"tk[i]","$2","$3","$4]=1 } END{ for(k in c) print "--case " k }' "$SRC_TABLE" | sort > "$OUT/cases.txt"
NC=$(wc -l < "$OUT/cases.txt")
[ "$NC" -gt 0 ] || fail "no cases made from $SRC_TABLE"
echo "tune615-bf16: ROCM=$ROCM TOKENS=$TOKENS cases=$NC out=$OUT"
export LD_LIBRARY_PATH="$ROCM/lib:$LD_LIBRARY_PATH" HIP_VISIBLE_DEVICES=0
HEAVY=$(grep -m1 ",8192,\|,16384,10240,2560" "$OUT/cases.txt" | sed 's/--case //')
[ -n "$HEAVY" ] && "$TUNE" --case "$HEAVY" --tuning-out "$OUT/warmup.txt" > "$OUT/warmup.log" 2>&1   # one case first: the clocks ramp
RAW=$OUT/raw.txt
START=$(date +%s)
# shellcheck disable=SC2046
"$TUNE" $(tr '\n' ' ' < "$OUT/cases.txt") --tuning-out "$RAW" > "$OUT/tune.log" 2>&1 || fail "tune_hipblaslt failed (tail): $(tail -3 "$OUT/tune.log" | tr '\n' ' ')"
echo "tune615-bf16: tuned in $(( $(date +%s) - START )) s"
VER=$(sed -n '2p' "$RAW" | awk '{print $3}')
[ "$VER" = "$EXPECT_VER" ] || fail "the table header says version $VER, expected $EXPECT_VER (wrong ROCM / BUILD pair?)"
python3 "$EXTEND" merge --table "$SRC_TABLE" --tuned "$RAW" --out "$OUT/gfx1100-hipblaslt-$VER.txt" || fail "merge failed"
echo "TUNE615B_DONE"
