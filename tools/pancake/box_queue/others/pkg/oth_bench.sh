#!/bin/sh
# oth_bench.sh VARIANT MODEL      (stages oth-bn-base-q36 oth-bn-base-orn oth-bn-boosts-q36 oth-bn-boosts-orn oth-bn-ctl-q36)   PC-written 2026-12-06 (agent a248922f), NOT RUN on the box.
# llama-bench prompt-processing (pp512 / pp2048 / pp8192 / pp32768) of ONE llama.cpp HIP build on ONE of OUR model files.  Not our engine: no nb102/rd_run.sh, no RD_PROOF lines, no rd_watch.py.
#   VARIANT  base | mmq | boosts | ctl   (the dir $D/others/llamacpp/build-VARIANT-102 made by oth_make.sh)
#   MODEL    q36 = Qwen3.6-35B-A3B UD-Q4_K_XL, 22,853,663,008 B, NVMe:  /home/dan/clone-of-d/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
#            orn = Ornith-1.5-35B Q4_K_M, 21,713,463,040 B, symlink to the HDD: /home/dan/clone-of-d/Strata-data/models-new/ornith-Q4_K_M/Ornith-1.5-35B-Q4_K_M.gguf  (-> /mnt/hdd1/archive-pancake/models-new/..., sha.ok file beside it)
# THE MODEL DOES NOT FIT THE 20 GB CARD (22.9 / 21.7 GB): the experts of the first N layers stay on the CPU (-ncmoe N).  llama.cpp then COPIES those experts to the GPU per ubatch for batches >= 32 rows (op offload):
#   the pp number of an arm with CPU experts is a PCIe-stream + kernel number, like our engine's streamed prompt path, NOT a pure-kernel number.  The kernel-level comparison is oth_kernels.sh (everything resident).
#   Arms (env NCMOE, default "40 24 16"): 40 = all experts CPU (max streaming), 24 = last 16 layers' experts on the GPU, 16 = last 24 layers (may OOM: the arm's rc is logged and the stage goes on).  ESTIMATE of VRAM: 0.5 GB of experts a layer (20 GB / 40), 2-3 GB non-expert, 1-2 GB compute buffer at -ub 2048.
# Comparable-benchmark protocol (see README-mmqothers.txt section 4): -fa 1, -b 2048 -ub 2048 (our engine prompt chunk = 2048 rows) as arm A and -ub 512 (llama.cpp default) as arm B, KV f16 (ours int8 by default: a known difference), -t 16 (our CPU pool = 16 threads),
#   -r 3 repetitions, mean +- stddev, the cold first run is a separate primer (-p 512 -r 1, result NOT kept in the table) after pf_preread.sh read the file into the page cache; llama-bench also does its own warmup.
#   Decode (-n 128) runs once at the end, informational: NEVER compare decode with prompt, nor Q4_K_XL with Q4_K_M, nor a build with another base commit.
# Guards: one GPU job at a time (busy / engine / VRAM-used gate), free disk floor 25 GiB, memory: page cache holds one model (22 GB) + CPU experts mmap'd: the engine must not be running; run the stage nbmemfix (hl/memfix.sh) AFTER it before any engine start.
# Proof (ROCm 10.2, llama.cpp has no 'engine started' line): (1) ldd of the binary resolves libamdhip64 / hipblas / rocblas under /opt/rocm/core-10.2; (2) the banner 'ggml_cuda_init: found 1 ROCm devices' + 'gfx1100' in the log;
#   (3) /proc/PID/maps sampler: every HIP library mapped is under core-10.2 (libamdhip64.so.7.17.x) -> OTH_RT_PROOF ok; (4) mini watchdog kills the exact llama-bench pid on a non-10.2 library (rc 7).  Last lines: OTH_PROOF ... / OTH_BENCH_DONE.
# Results: $R/oth/STAGE.{log,summary.md}, $R/oth/STAGE.ARM.jsonl (llama-bench -o jsonl), $R/STAGE.rc
# ESTIMATE of runtime: model read 1-8 min (HDD for orn), per arm 3-8 min => 15-35 min a stage; with ub 512 and all experts on the CPU the pp32768 rows may be slower (the CPU does some of the work): set OTH_PP to cut.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
. "${OTH_C:-$HERE}/oth_common.sh"
V=${1:-}; M=${2:-}
case "$V" in base|mmq|boosts|ctl) ;; *) echo "usage: oth_bench.sh base|mmq|boosts|ctl q36|orn"; exit 2;; esac
case "$M" in
  q36) MODEL=/home/dan/clone-of-d/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf; MSIZE=22853663008;;
  orn) MODEL=/home/dan/clone-of-d/Strata-data/models-new/ornith-Q4_K_M/Ornith-1.5-35B-Q4_K_M.gguf; MSIZE=21713463040;;
  *) echo "usage: oth_bench.sh base|mmq|boosts|ctl q36|orn"; exit 2;;
esac
STAGE=oth-bn-$V-$M; RCNAME=$STAGE
B=$O/llamacpp/build-$V-102; BIN=$B/bin/llama-bench
NCMOE=${NCMOE:-"40 24 16"}; PP=${OTH_PP:-512,2048,8192,32768}; REPS=${OTH_REPS:-3}; THREADS=${OTH_THREADS:-16}
[ -x "$BIN" ] || { say "ERROR no $BIN (stage oth-mk-$V)"; finish 2; }
[ "$(cat "$R/oth-mk-$V.rc" 2>/dev/null)" = 0 ] || { say "ERROR results/oth-mk-$V.rc is not 0 (the build is not USABLE)"; finish 2; }
[ -r "$MODEL" ] || { say "ERROR cannot read $MODEL"; finish 2; }
SZ=$(stat -L -c %s "$MODEL"); [ "$SZ" = "$MSIZE" ] || { say "ERROR size $SZ of $MODEL is not $MSIZE: not the file our engine uses"; finish 2; }
need_floor "$D"
rocm102_env
gpu_must_be_idle
# pre-read (page cache), reads only; the harness of our engine does the same before a screen
[ -f "$D/pf/pf_preread.sh" ] && sh "$D/pf/pf_preread.sh" "$MODEL" | tail -2 | tee -a "$NR/$STAGE.log"
say "header: variant=$V model=$M file=$MODEL bin=$BIN sha256=$(sha256sum "$BIN" | cut -d' ' -f1) head=$(head -1 "$NR/oth-mk-$V.head.txt" 2>/dev/null)"
say "runtime: $($ROCM102/bin/hipconfig --version 2>/dev/null | head -1) libamdhip64=$(ls $ROCM102/lib | grep -E '^libamdhip64\.so\.[0-9.]+-' | head -1)  box clock $(date '+%F %T')  free RAM $(free -g | awk 'NR==2{print $4}') GiB"
ldd "$BIN" > "$NR/$STAGE.ldd.txt" 2>&1
for lib in libamdhip64 libhipblas librocblas; do
  l=$(grep "$lib" "$NR/$STAGE.ldd.txt" | head -1); [ -n "$l" ] || continue
  ldd_file=$(readlink -f "$(echo "$l" | awk '{print $3}')" 2>/dev/null); case "$ldd_file" in "$ROCM102"/*) say "ldd OK $lib -> $ldd_file";; *) say "ERROR ldd WRONG $lib -> $ldd_file"; finish 5;; esac
done
oth_rtp_start "$NR/$STAGE.rtp"
RC_ALL=0; ROWS=0
run_one() {   # run_one TAG ARGS...   (background + exact-pid watchdog; stdout = jsonl to file, stderr = progress to the log)
  tag=$1; shift
  MARK=$NR/$STAGE.$tag.watch.fired
  "$BIN" -m "$MODEL" -ngl 99 -fa 1 -t "$THREADS" --progress -o jsonl "$@" > "$NR/$STAGE.$tag.jsonl" 2> "$NR/$STAGE.$tag.err" &
  CP=$!; oth_watch_start "$CP" "$MARK"
  wait "$CP"; rc=$?; oth_watch_stop
  say "arm $tag rc=$rc rows=$(grep -c . "$NR/$STAGE.$tag.jsonl" 2>/dev/null) ($(tail -1 "$NR/$STAGE.$tag.err" | cut -c1-120))"
  if [ -f "$MARK" ]; then say "$(cat "$MARK")"; RC_ALL=7; fi
  return $rc; }
# primer: cold first run, result discarded
FIRSTN=$(echo $NCMOE | awk '{print $1}')
say "primer (cold run, discarded): ncmoe=$FIRSTN"; run_one primer -ncmoe "$FIRSTN" -b 2048 -ub 2048 -p 512 -n 0 -r 1
grep -a -m1 "ggml_cuda_init" "$NR/$STAGE.primer.err" | tee -a "$NR/$STAGE.log"
grep -a -q "gfx1100" "$NR/$STAGE.primer.err" || say "WARN no gfx1100 in the banner (read $NR/$STAGE.primer.err)"
for N in $NCMOE; do
  for UB in 2048 512; do
    tag=n$N-ub$UB
    run_one "$tag" -ncmoe "$N" -b 2048 -ub "$UB" -p "$PP" -n 0 -r "$REPS" --delay 3 && ROWS=$((ROWS + 1))
    [ "$RC_ALL" = 7 ] && break 2
  done
done
# decode, informational only
TGN=${TGN:-24}; [ "$RC_ALL" = 7 ] || run_one tg -ncmoe "$TGN" -b 2048 -ub 512 -p 0 -n 128 -r "$REPS"
oth_rtp_stop
RTV=$(oth_rtp_verdict "$NR/$STAGE.rtp"); echo "$RTV" | tee -a "$NR/$STAGE.log"; case "$RTV" in *BAD*) RC_ALL=7;; esac
python3 -I "$HERE/oth_sum.py" "$NR" "$STAGE" > "$NR/$STAGE.summary.md" 2>&1; cat "$NR/$STAGE.summary.md"
f=$(free_gib "$D"); say "free disk ${f:-?} GiB"
PV=ok; [ "$RC_ALL" = 7 ] && PV=BAD
echo "OTH_PROOF stage=$STAGE ldd=ok rt=$(echo "$RTV" | awk '{print $2}') watch=$([ "$RC_ALL" = 7 ] && echo fired || echo ok) arms_ok=$ROWS proof=$PV" | tee -a "$NR/$STAGE.log"
echo "OTH_BENCH_DONE stage=$STAGE (run nbmemfix next: the page cache holds the model)"
[ "$RC_ALL" = 7 ] && finish 7
[ "$ROWS" -ge 1 ] || finish 6
finish 0
