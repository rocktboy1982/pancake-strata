#!/bin/sh
# oth_kernels.sh VARIANT      (stages oth-kn-base oth-kn-mmq oth-kn-boosts oth-kn-ctl)   PC-written 2026-12-06 (agent a248922f), NOT RUN on the box.
# KERNEL-LEVEL comparison: test-backend-ops perf, MUL_MAT + MUL_MAT_ID, ROCm0 only, on the shapes of OUR model class (patch test_backend_ops_ours.patch, switch OURS_ONLY=1, OURS_NS=512,1024,2048),
# everything resident on the card (no PCIe stream): the number is "us/run" and "TFLOPS" = effective ops of the whole op (2*m*k*n [*n_used]); for the quantised types the activations are quantised to Q8_1 inside the op (MMQ) or the weights
# dequantised to f16 + hipBLAS (llama.cpp's own RDNA3 rule in mmq.cu: Q6_K only for ne11 <= 128, Q2_K ne11 <= 128, IQ2_XS/IQ2_S ne11 <= 128, MoE with >= 64 experts always MMQ; PR #18537 / #18202).
# Shapes (hidden 2048, routed FFN 512, 256 experts, 8 used; ESTIMATE from the state log, NOT read from the GGUF header): MUL_MAT_ID gate/up m=512 k=2048 (b=broadcast), down m=2048 k=512; MUL_MAT 512x2048, 2048x512, 8192x2048, 2048x4096; n in {512,1024,2048}.
#   Coordinate with the shapes of agent aaf44b3d's microbench (branch port/v0227-mmq at C:\Users\iancu\repos\mq27: NO microbench file was pushed when this was written): edit OURS_NS and the patch block, not the script.
# Types: Q4_K Q5_K Q6_K Q8_0 IQ4_XS IQ3_S Q2_K (Q2_0 is OUR type: not in this llama.cpp tree as far as read: UNVERIFIED).  Same proof + watchdog + guards as oth_bench.sh.  ESTIMATE of runtime: 2-6 min (about 147 cases, each ~1 s of timing).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
. "${OTH_C:-$HERE}/oth_common.sh"
V=${1:-}
case "$V" in base|mmq|boosts|ctl) ;; *) echo "usage: oth_kernels.sh base|mmq|boosts|ctl"; exit 2;; esac
STAGE=oth-kn-$V; RCNAME=$STAGE
B=$O/llamacpp/build-$V-102; TBO=$B/bin/test-backend-ops
[ -x "$TBO" ] || { say "ERROR no $TBO (stage oth-mk-$V)"; finish 2; }
[ "$(cat "$R/oth-mk-$V.rc" 2>/dev/null)" = 0 ] || { say "ERROR results/oth-mk-$V.rc is not 0"; finish 2; }
grep -q -a "OURS_ONLY" "$TBO" || { say "ERROR this test-backend-ops binary has no OURS_ONLY switch (the patch did not apply for variant $V: read results/oth/oth-mk-$V.patch.log)"; finish 2; }
need_floor "$D"; rocm102_env; gpu_must_be_idle
say "header: variant=$V tbo=$TBO sha256=$(sha256sum "$TBO" | cut -d' ' -f1) head=$(head -1 "$NR/oth-mk-$V.head.txt" 2>/dev/null) clock $(date '+%F %T')"
ldd "$TBO" > "$NR/$STAGE.ldd.txt" 2>&1
for lib in libamdhip64 libhipblas librocblas; do
  l=$(grep "$lib" "$NR/$STAGE.ldd.txt" | head -1); [ -n "$l" ] || continue
  f=$(readlink -f "$(echo "$l" | awk '{print $3}')" 2>/dev/null); case "$f" in "$ROCM102"/*) say "ldd OK $lib -> $f";; *) say "ERROR ldd WRONG $lib -> $f"; finish 5;; esac
done
export OURS_ONLY=1 OURS_NS=${OURS_NS:-512,1024,2048}
oth_rtp_start "$NR/$STAGE.rtp"
RC_ALL=0
for pass in 1 2; do     # two passes: the second one is the kept one (the first warms clocks / code cache); both are in the log
  OUT=$NR/$STAGE.pass$pass.txt; MARK=$NR/$STAGE.pass$pass.watch.fired
  "$TBO" perf -b ROCm0 -o MUL_MAT_ID,MUL_MAT > "$OUT" 2> "$NR/$STAGE.pass$pass.err" &
  CP=$!; oth_watch_start "$CP" "$MARK"; wait "$CP"; rc=$?; oth_watch_stop
  say "pass $pass rc=$rc lines=$(grep -c ' runs - ' "$OUT")"
  [ -f "$MARK" ] && { say "$(cat "$MARK")"; RC_ALL=7; break; }
done
oth_rtp_stop
RTV=$(oth_rtp_verdict "$NR/$STAGE.rtp"); echo "$RTV" | tee -a "$NR/$STAGE.log"; case "$RTV" in *BAD*) RC_ALL=7;; esac
grep -a -m1 "ggml_cuda_init" "$NR/$STAGE.pass2.err" "$NR/$STAGE.pass2.txt" 2>/dev/null | head -1 | tee -a "$NR/$STAGE.log"
python3 -I "$HERE/oth_sum.py" --kernels "$NR/$STAGE.pass2.txt" > "$NR/$STAGE.summary.md" 2>&1; cat "$NR/$STAGE.summary.md"
echo "OTH_PROOF stage=$STAGE ldd=ok rt=$(echo "$RTV" | awk '{print $2}') watch=$([ "$RC_ALL" = 7 ] && echo fired || echo ok)" | tee -a "$NR/$STAGE.log"
[ "$RC_ALL" = 7 ] && finish 7
[ "$(grep -c ' runs - ' "$NR/$STAGE.pass2.txt")" -ge 20 ] || { say "ERROR fewer than 20 measured cases"; finish 6; }
finish 0
