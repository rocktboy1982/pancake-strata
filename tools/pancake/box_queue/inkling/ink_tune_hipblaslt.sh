#!/bin/sh
# ink_tune_hipblaslt.sh (stage inktune): calibrate a hipBLASLt table for the dense GEMMs of Inkling-2-Mini (D 2304, q 3072, kv 1024, rank-64 controllers) on the RX 7900 XT.
# Box job, idle box only, NOT RUN (PC session 2026-12-03).  Modelled on pfwt/tools/pancake/box_chains/tune-hipblaslt.v1.sh (the script behind stage tune102p).
# What it does: runs the SAME tool (tune_hipblaslt, already built in build-p24 for ROCm 10.0 and build-p24-102 for 10.2) on the Inkling cases file ink_cases.txt
#   (one `--case dtype,T,N,K,ldy` per line; 43 bf16 cases; INK_TUNE_EXPERTS=1 adds ink_cases_experts.txt, 12 f16 cases for the unpack-once expert GEMMs).
# The shipped tables are NEVER touched: everything is written into the NEW folders  $D/tuneink100  (ROCm 10.0, header version 100401)  and  $D/tuneink102  (ROCm 10.2, 100500).
# Env:  INK_TUNE_ROCMS   "10.0" (default) | "10.2" | "10.0 10.2"   (one pass per ROCm tree; the tuner links the hipBLASLt it finds through LD_LIBRARY_PATH)
#       INK_TUNE_EXPERTS 0 (default) | 1
#       INK_TUNE_WORKSPACE_MIB 32 (default: the engine's own workspace, ink_hip_blaslt.hpp ws_bytes_ = 32 MiB)
# Output per pass: $OUT/cases.txt (the cases used), raw-*.txt (tuner table), tune.log (full tuner output), gfx1100-hipblaslt-<ver>.txt (the table), report.txt (speedup vs hipblasGemmEx per case).
# Idempotent: a pass whose final table exists is skipped (delete the folder or the table to redo).  Last line: INKTUNE_DONE rc=N.
D=/home/dan/clone-of-d/pancake-box/leads-test
IK=$D/inkling
RES=$D/results/ink
mkdir -p "$RES" "$D/tmp"
ROCMS=${INK_TUNE_ROCMS:-"10.0"}
WS=${INK_TUNE_WORKSPACE_MIB:-32}
finish() { echo "INKTUNE_DONE rc=$1"; echo "$1" > "$RES/inktune.rc"; exit "$1"; }
fail() { echo "ERROR ink_tune_hipblaslt: $*"; finish 2; }
say() { echo "$(date '+%F %T') $*"; }
[ -f "$IK/ink_cases.txt" ] || fail "no $IK/ink_cases.txt (scp it with the other files)"
# the box must be idle (same busy words as the shipped tuner script; the brackets keep this very pattern from matching itself)
if pgrep -f "[n]inja|[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[c]test|[t]une_hipblaslt|[r]ocprof|[s]trata-inkling" >/dev/null 2>&1; then fail "the box is busy: not starting"; fi
FREE=$(df -B1 --output=avail "$D" | tail -1 | tr -d ' ')
[ "$FREE" -gt 26843545600 ] || fail "less than 25 GiB free (disk floor)"
rc_all=0
for V in $ROCMS; do
  case "$V" in
    10.0) ROCM=/opt/rocm/core-10.0; BUILD=$D/build-p24;     OUT=$D/tuneink100; EXPECT_VER=100401;;
    10.2) ROCM=/opt/rocm/core-10.2; BUILD=$D/build-p24-102; OUT=$D/tuneink102; EXPECT_VER=100500;;
    *) say "unknown ROCm $V (10.0 or 10.2)"; rc_all=2; continue;;
  esac
  [ -d "$ROCM/lib" ] || { say "ERROR: no ROCm tree $ROCM"; rc_all=2; continue; }
  TUNE=$BUILD/tune_hipblaslt
  [ -x "$TUNE" ] || { say "ERROR: no $TUNE (built by the stages that made build-p24 / build-p24-102)"; rc_all=2; continue; }
  FINAL=$OUT/gfx1100-hipblaslt-$EXPECT_VER.txt
  if [ -f "$FINAL" ]; then say "pass $V: $FINAL exists, skipped"; continue; fi
  mkdir -p "$OUT" || { say "ERROR: cannot create $OUT"; rc_all=2; continue; }
  cp "$IK/ink_cases.txt" "$OUT/cases.txt"
  [ "${INK_TUNE_EXPERTS:-0}" = "1" ] && [ -f "$IK/ink_cases_experts.txt" ] && cat "$IK/ink_cases_experts.txt" >> "$OUT/cases.txt"
  NC=$(wc -l < "$OUT/cases.txt")
  say "pass $V: ROCM=$ROCM tool=$TUNE cases=$NC workspace=${WS}MiB out=$OUT"
  export LD_LIBRARY_PATH="$ROCM/lib" HIP_VISIBLE_DEVICES=0
  # one heavy warm-up case first (the clocks ramp; the first case of a fresh process would time its baseline with slow clocks), output discarded
  "$TUNE" --workspace-mib "$WS" --case "bf16,8192,8576,2304,8576" --tuning-out "$OUT/warmup.txt" > "$OUT/warmup.log" 2>&1
  RAW=$OUT/raw-$(date +%H%M%S).txt
  START=$(date +%s)
  # shellcheck disable=SC2046
  "$TUNE" --workspace-mib "$WS" $(tr '\n' ' ' < "$OUT/cases.txt") --tuning-out "$RAW" > "$OUT/tune.log" 2>&1 || { say "ERROR: tuner failed: $(tail -3 "$OUT/tune.log" | tr '\n' ' ' | cut -c1-300)"; rc_all=2; continue; }
  say "pass $V: tuned in $(( $(date +%s) - START )) s"
  HDR=$(sed -n '2p' "$RAW"); ARCH=$(echo "$HDR" | awk '{print $2}'); VER=$(echo "$HDR" | awk '{print $3}')
  [ "$VER" = "$EXPECT_VER" ] || { say "ERROR: header says version $VER, expected $EXPECT_VER (wrong ROCM / BUILD pair?)"; rc_all=2; continue; }
  { echo "# $ARCH hipBLASLt $VER: Inkling-2-Mini dense GEMMs (ink_tune_hipblaslt.sh, ROCm $V, cases = ink_cases.txt)"; sed -n '2p' "$RAW"; awk 'NR>2 && NF>=6' "$RAW"; } > "$FINAL.tmp"
  DUP=$(awk '!/^#/ && NF>=6 && NR>2 {k=$1" "$2" "$3" "$4" "$5; if (seen[k]++) print k}' "$FINAL.tmp" | head -1)
  [ -z "$DUP" ] || { say "ERROR: duplicate key $DUP"; rc_all=2; continue; }
  mv "$FINAL.tmp" "$FINAL"
  NR_ROWS=$(awk '!/^#/ && NF>=6 && NR>2' "$FINAL" | wc -l)
  say "pass $V: $NR_ROWS rows of $NC cases in $FINAL (header: $(sed -n '2p' "$FINAL"))"
  # per-case speedup against hipblasGemmEx (lt_best lines carry speedup_vs_hipblasGemmEx or mean_ms; the raw line is kept in the report)
  grep '^lt_best' "$OUT/tune.log" | sed 's/solution=[^ ]* kernel=[^ ]* algo_config_hex=[^ ]* //' > "$OUT/report.txt"
  say "pass $V: report $OUT/report.txt ($(wc -l < "$OUT/report.txt") lt_best lines; cases with no valid algorithm: $(grep -c '^lt_unsupported.*no_valid_heuristics' "$OUT/tune.log"))"
done
finish "$rc_all"
