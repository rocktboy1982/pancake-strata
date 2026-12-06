#!/bin/sh
# oth_ceiling.sh      (stage oth-ceil)   PC-written 2026-12-06 (agent a248922f), NOT RUN on the box.
# Builds int8_ceiling.hip.cpp (rocBLAS + hipBLASLt int8 / f16 GEMM, the library CEILING at our prompt-chunk shapes) with the ROCm 10.2 hipcc into $D/others/ceiling/ and runs it (default shapes, then --shapes big = the 4096^3 / 8192^3 sizes third parties quote).
# The source was syntax-checked on the PC against a hipBLASLt STUB header (no hipblaslt.h on the PC) and the real rocBLAS 6.2 header: the hipBLASLt call names are from memory (UNVERIFIED): a compile error here is the expected first finding, fix the source, not the stage.
# Guards / proof: same as oth_bench.sh (idle GPU, floor 25 GiB, ldd under core-10.2, maps sampler, mini watchdog).  Build ~1 min, run ~1-3 min (ESTIMATE).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
. "${OTH_C:-$HERE}/oth_common.sh"
STAGE=oth-ceil; RCNAME=$STAGE
C=$O/ceiling; SRC=$HERE/int8_ceiling.hip.cpp; BIN=$C/int8_ceiling
[ -f "$SRC" ] || { say "ERROR no $SRC"; finish 2; }
need_floor "$D"; rocm102_env; gpu_must_be_idle
mkdir -p "$C" || finish 2
cp "$SRC" "$C/int8_ceiling.hip.cpp"
say "build start: $(hipcc --version 2>&1 | head -2 | tr '\n' ' ')"
hipcc -O2 --offload-arch=gfx1100 "$C/int8_ceiling.hip.cpp" -o "$BIN" -L"$ROCM102/lib" -lrocblas -lhipblaslt > "$C/build.log" 2>&1 || { tail -15 "$C/build.log"; say "ERROR compile failed (see $C/build.log)"; finish 1; }
ldd "$BIN" > "$NR/$STAGE.ldd.txt" 2>&1
for lib in libamdhip64 libhipblaslt librocblas; do
  l=$(grep "$lib" "$NR/$STAGE.ldd.txt" | head -1); [ -n "$l" ] || continue
  f=$(readlink -f "$(echo "$l" | awk '{print $3}')" 2>/dev/null); case "$f" in "$ROCM102"/*) say "ldd OK $lib -> $f";; *) say "ERROR ldd WRONG $lib -> $f"; finish 5;; esac
done
oth_rtp_start "$NR/$STAGE.rtp"; RC_ALL=0
for sh in default big; do
  OUT=$NR/$STAGE.$sh.txt; MARK=$NR/$STAGE.$sh.watch.fired
  "$BIN" --shapes $sh --reps 5 --iters 30 > "$OUT" 2>&1 &
  CP=$!; oth_watch_start "$CP" "$MARK"; wait "$CP"; rc=$?; oth_watch_stop
  say "run $sh rc=$rc lines=$(grep -c TOPS "$OUT")"; cat "$OUT"
  [ -f "$MARK" ] && { say "$(cat "$MARK")"; RC_ALL=7; break; }
done
oth_rtp_stop; RTV=$(oth_rtp_verdict "$NR/$STAGE.rtp"); echo "$RTV" | tee -a "$NR/$STAGE.log"; case "$RTV" in *BAD*) RC_ALL=7;; esac
echo "OTH_PROOF stage=$STAGE ldd=ok rt=$(echo "$RTV" | awk '{print $2}') watch=$([ "$RC_ALL" = 7 ] && echo fired || echo ok)" | tee -a "$NR/$STAGE.log"
[ "$RC_ALL" = 7 ] && finish 7
[ "$(grep -c 'best' "$NR/$STAGE.default.txt")" -ge 1 ] || { say "no library produced a TOPS number (all FAILED: int8 / f16 GEMM unsupported or API mismatch: read the lines above)"; finish 6; }
finish 0
