#!/bin/sh
# tune-hipblaslt.v1.sh - re-tune the hipBLASLt table of the prompt GEMMs past T 8192 (specs 615 and 614; LEADS.md Part T T2 / T28).  Box job, idle box only,
# NOT RUN yet.  Parameters (environment):
#   ROCM        ROCm tree the table is made FOR (its libhipblaslt decides the solution ids):  the resolved ROCm root (default, spec 615) or /opt/rocm/core-10.2 (spec 614)
#   BUILD       build dir that holds tune_hipblaslt, built with the SAME ROCM (default $LT/build-prefill; for 10.2: $LT/build-prefill-r102).  Missing: built here
#               with `cmake --build $BUILD --target tune_hipblaslt` (the target is in engine/cmake/strata_gpu_engine.cmake, links hip::host roc::hipblas roc::hipblaslt)
#   OUT         output dir (default $LT/tune100; for 10.2: $LT/tune102).  The file written is $OUT/<arch>-hipblaslt-<version>.txt (the name the engine's own lookup uses)
#   EXPECT_VER  the version the header must carry: 100401 for core-10.0, 100500 for core-10.2.  A different header version stops the job (the engine refuses a table of
#               another hipBLASLt version, and the 10.0 run must stay 100401 so that the preset's STRATA_HIPBLASLT_TUNING loads it)
#   SRC_TABLE   the table whose shapes are used (default terminal/tools/hip/gfx1100-hipblaslt-100401.txt of the worktree: the 45 rows ARE the shape list of this preset, tuned
#               on this model's dense GEMMs; STRATA_HIPBLASLT_VERBOSE=1 in spec 613 lists any shape the engine runs that is not in it)
#   TOKENS      T buckets to tune (default 8192,16384,32768: the gfx11 bare --prefill auto takes 32768-token chunks, closest() served them with the 8192 row)
#   MODE        new (default, spec 615): tune only the shapes that have a T 8192 row, at TOKENS; the result = the old rows below the smallest TOKENS + the new rows
#               full (spec 614, ROCm 10.2): tune EVERY row of SRC_TABLE at its own T, plus the same shapes at TOKENS; the result = the new rows only
# Shape list (from SRC_TABLE, MODE new): bf16 N,K,ldy = 10240,2560,10240  10240,320,10240  128,2560,128  2560,2560,2560  320,10240,320  4,10240,4  48,2560,96  512,2560,512;
#   f16 N,K,ldy = 10240,2560,10240  12288,2560,12288  2560,6144,2560  2560,640,2560  512,2560,512  6144,2560,6144  640,2560,640  (15 shapes x 3 buckets = 45 cases);
#   MODE full adds the small-T rows (128..6144 of 10240 x 2560, f16 1280 x 2560 at 8..999, N 1 / 4 / 48 / 128 rows).
# Time: NOT MEASURED.  The tool times every algorithm the library lists per case (docs/AMD_HIP.md: a few minutes for the 26-case table); 45 cases with T up to 32768 will be
#   longer: plan 20-40 min, 60 min for MODE full.  The first case of a fresh process times with the clocks still ramping, so the script runs one heavy warm-up case first.
# Run:   sh ./tune-hipblaslt.v1.sh        e.g.   ROCM=/opt/rocm/core-10.2 BUILD=$LT/build-prefill-r102 OUT=$LT/tune102 EXPECT_VER=100500 MODE=full sh ./tune-hipblaslt.v1.sh
# Use:   the arm env STRATA_HIPBLASLT_TUNING=$OUT/gfx1100-hipblaslt-<version>.txt (specs 614 / 615 point at tune102/ and tune100/ under $LT).
# Writes only into $OUT.  Ends with the line TUNE_HIPBLASLT_DONE (or ERROR ...).
LT=${LT:-/home/dan/clone-of-d/pancake-box/leads-test}
. "$(dirname "$0")/../rocm_root.sh"   # STRATA_ROCM_ROOT, else the highest /opt/rocm/core-X.Y; one line + exit 3 when unusable
ROCM=${ROCM:-$STRATA_ROCM_ROOT}
BUILD=${BUILD:-$LT/build-prefill}
OUT=${OUT:-$LT/tune100}
EXPECT_VER=${EXPECT_VER:-100401}
TOKENS=${TOKENS:-8192,16384,32768}
MODE=${MODE:-new}
HERE=$(cd "$(dirname "$0")" && pwd)
SRC_TABLE=${SRC_TABLE:-$HERE/../../../terminal/tools/hip/gfx1100-hipblaslt-100401.txt}
fail() { echo "ERROR tune-hipblaslt: $*"; exit 2; }
[ -f "$SRC_TABLE" ] || fail "no table at $SRC_TABLE"
[ -d "$ROCM/lib" ] || fail "no ROCm tree at $ROCM"
case "$MODE" in new|full) ;; *) fail "MODE must be new or full";; esac
if pgrep -f "[n]inja|[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[c]test|[t]une_hipblaslt|[r]ocprof" >/dev/null 2>&1; then fail "the box is busy: not starting"; fi
mkdir -p "$OUT" || fail "cannot create $OUT"
TUNE=$BUILD/tune_hipblaslt
if [ ! -x "$TUNE" ]; then
  [ -f "$BUILD/CMakeCache.txt" ] || fail "no build dir $BUILD (build it first: pf-build with ROCM=$ROCM)"
  PATH="$ROCM/bin:$PATH" cmake --build "$BUILD" --target tune_hipblaslt > "$OUT/build-tune.log" 2>&1 || fail "tune_hipblaslt did not build (see $OUT/build-tune.log)"
fi
[ -x "$TUNE" ] || fail "no $TUNE"
# cases: --case dtype,T,N,K,ldy ; table row = dtype N K ldy T solution
MINT=$(echo "$TOKENS" | tr ',' '\n' | sort -n | head -1)
awk -v toks="$TOKENS" -v mode="$MODE" 'BEGIN{n=split(toks,tk,",")}
  NR>2 && NF>=6 && $1!="" {
    key=$1","$2","$3","$4
    if (mode=="full") { c[$1","$5","$2","$3","$4]=1 }
    if ($5==8192 && $2>1) { for(i=1;i<=n;i++) c[$1","tk[i]","$2","$3","$4]=1 }
  }
  END{ for(k in c) print "--case " k }' "$SRC_TABLE" | sort > "$OUT/cases.txt"
NC=$(wc -l < "$OUT/cases.txt")
[ "$NC" -gt 0 ] || fail "no cases made from $SRC_TABLE"
echo "tune-hipblaslt: ROCM=$ROCM MODE=$MODE TOKENS=$TOKENS cases=$NC out=$OUT"
HEAVY=$(grep -m1 "bf16,8192,10240,2560,10240" "$OUT/cases.txt" | sed 's/--case //')
RAW=$OUT/raw-$(date +%H%M%S).txt
export LD_LIBRARY_PATH="$ROCM/lib:$LD_LIBRARY_PATH" HIP_VISIBLE_DEVICES=0
# one heavy warm-up case first (clocks ramp), output discarded
[ -n "$HEAVY" ] && "$TUNE" --case "$HEAVY" --tuning-out "$OUT/warmup.txt" > "$OUT/warmup.log" 2>&1
START=$(date +%s)
# shellcheck disable=SC2046
"$TUNE" $(tr '\n' ' ' < "$OUT/cases.txt") --tuning-out "$RAW" > "$OUT/tune.log" 2>&1 || fail "tune_hipblaslt failed (tail of $OUT/tune.log): $(tail -3 "$OUT/tune.log" | tr '\n' ' ')"
echo "tune-hipblaslt: tuned in $(( $(date +%s) - START )) s"
HDR=$(sed -n '2p' "$RAW")
ARCH=$(echo "$HDR" | awk '{print $2}'); VER=$(echo "$HDR" | awk '{print $3}')
[ "$VER" = "$EXPECT_VER" ] || fail "the table header says version $VER, expected $EXPECT_VER (wrong ROCM / BUILD pair?)"
FINAL=$OUT/$ARCH-hipblaslt-$VER.txt
{
  echo "# $ARCH hipBLASLt $VER: T buckets $TOKENS re-tuned on $ROCM (tune-hipblaslt.v1.sh, MODE $MODE); rows below $MINT kept from $(basename "$SRC_TABLE") when MODE is new"
  sed -n '2p' "$RAW"
  if [ "$MODE" = "new" ]; then awk -v m="$MINT" 'NR>2 && NF>=6 && $5+0<m+0' "$SRC_TABLE"; fi
  awk 'NR>2 && NF>=6' "$RAW"
} > "$FINAL.tmp" || fail "cannot write $FINAL.tmp"
# the loader refuses a duplicate (type n k ldy t) key: check before the file is named
DUP=$(awk '!/^#/ && NF>=6 && NR>2 {k=$1" "$2" "$3" "$4" "$5; if (seen[k]++) print k}' "$FINAL.tmp" | head -1)
[ -z "$DUP" ] || fail "duplicate key in the merged table: $DUP"
mv "$FINAL.tmp" "$FINAL" || fail "cannot name $FINAL"
echo "tune-hipblaslt: $(awk '!/^#/ && NF>=6 && NR>2' "$FINAL" | wc -l) rows in $FINAL (header: $(sed -n '2p' "$FINAL"))"
echo "TUNE_HIPBLASLT_DONE"
