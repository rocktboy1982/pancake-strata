#!/bin/sh
# q4_base.sh (stage q4base): the stock v0.2.27 Qwen4-35B-A3B UD-IQ4_XS baseline = ONE screen (our harness: tools/pancake/abtest.py --tier screen) on the q4l build, ROCm 10.2.  PC-written 2026-12-05, NOT RUN.
# Needs q4proof rc 0 (reads $D/q4/mtp_route.txt, ple_io.txt, proof_label.txt).  Arms (spec 1802, written by q4_spec.py): spec3 (upstream default K) | spec2 | spec4 | nomtp (control: no --mtp) | spec3-late (drift); Q4_ARMS=comma list cuts them (first must stay spec3).
# Cases: short, edit, longdec32k (decode); long3k, long64k (prefill).  No pancake member, no STRATA_* env (stock).  Settings are v0.2.27's own (docs/QWEN4_35B.md + qwen4_family.gguf_engine_args), --max-context 73728.
# Budget: <= 45 min (ESTIMATE: 5 arms x 6-9 min; nothing here was timed): the stage timeout is 2900 s; a cut run prints which arms are missing; re-run with Q4_ARMS naming only them (the first arm must be spec3: it is then the new base).
# After the run q4_sum.py prints per start: arm (from the engine-started line), requests with prompt / decode tok/s, drafts A/O, expert-cache hit rate, PLE / cache-slot / chunk census lines.  A drafter start with accepted 0 = VOID (rc 6).
# rc: 0 | 2 inputs | 3 floors / busy | 6 void arm | 7 abtest failed / timed out with no engine log.  Last line Q4BASE_DONE rc=N.
set -u
STAGE=q4base
. "${Q4_Q:-${Q4_D:-/home/dan/clone-of-d/pancake-box/leads-test}/q4}/q4_common.sh"
H=${Q4_HARNESS:-$D/pos27wt}
need_nvme; need_hdd 1
busy && { say "ERROR box busy"; finish 3; }
[ "$(cat "$R/q4proof.rc" 2>/dev/null)" = 0 ] || { say "ERROR results/q4proof.rc is not 0: no baseline without the MTP proof"; finish 2; }
ROUTE=$(cat "$Q/mtp_route.txt" 2>/dev/null); PLEIO=$(cat "$Q/ple_io.txt" 2>/dev/null)
case "$ROUTE" in bf16|sc) :;; *) say "ERROR no valid $Q/mtp_route.txt"; finish 2;; esac
[ -x "$EXE" ] || { say "ERROR no $EXE"; finish 2; }
[ -f "$H/tools/pancake/abtest.py" ] || { say "ERROR no harness tree $H"; finish 2; }
ARMS=${Q4_ARMS:-spec3,spec2,spec4,nomtp,late}
GEN=$Q/gen; mkdir -p "$GEN"
PFH=${PF_HERE:-$D/pf}
export PATH=$ROCM/bin:$PATH LD_LIBRARY_PATH=$ROCM/lib ROCM_PATH=$ROCM HIP_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 ABTEST_PYTHON=$PY ABTEST_PREREAD=${PREREAD:-0} TMPDIR=$D/tmp
mkdir -p "$TMPDIR"; export Q4_D=$D Q4_HDDROOT=$HDDROOT Q4_EXE=$EXE
STAMP=$(date +%Y%m%d-%H%M%S)
LOG=$QR/q4base-$STAMP.engine.log; : > "$LOG"
SPEC=$("$PY" -I "$Q/q4_spec.py" base --route "$ROUTE" --out-dir "$GEN" --ple-io "$PLEIO" --log "$LOG" --arms "$ARMS") || { say "ERROR q4_spec.py failed (arms: $ARMS)"; finish 2; }
{ echo "Q4BASE_HEADER stamp=$STAMP route=$ROUTE ple_io='${PLEIO}' arms=$ARMS proof_label=$(cat "$Q/proof_label.txt" 2>/dev/null)"
  echo "binary=$EXE sha256=$(sha256sum "$EXE" | cut -d' ' -f1) head=$(head -1 "$R/q4make-head.txt" 2>/dev/null)"
  echo "spec=$SPEC harness=$H ($(git -C "$H" log --oneline -1 2>/dev/null))"
  echo "rocm=$ROCM libhipblaslt=$(ls "$ROCM/lib" | grep -E '^libhipblaslt\.so' | head -2 | tr '\n' ' ')"
  echo "hdd_free_gib=$(free_gib "$HDDROOT_MNT") nvme_free_gib=$(free_gib "$NVME") memlock_kb=$(ulimit -l)"; } | tee "$QR/q4base-$STAMP.header"
say "abtest start $(date +%T) (timeout 2900 s)"
TAIL="--tier screen"
if [ "${PREREAD:-0}" = 1 ]; then
  # LEAN: arms without late (q4_spec.py), noise-gate repeats off (--retries 0: q4base ran nomtp 3 times = 3 of 9 starts), pre-read of the packs, verdict from the stored floor
  TAIL=$("$PY" "$PFH/pf_lean.py" args --pmin 0 ${LEAN_BLOCK:+--block $LEAN_BLOCK} --retries "${LEAN_RETRIES:-0}") || { say "ERROR lean args"; finish 2; }
  sh "$PFH/pf_preread.sh" $("$PY" "$PFH/pf_lean.py" packs "$SPEC") 2>&1 | tail -3 | tee -a "$QR/q4base.log"
fi
"$PY" "$PFH/pf_harness_args.py" --abtest "$H/tools/pancake/abtest.py" -- "$SPEC" $TAIL --out "$QR/q4base-$STAMP.jsonl" > /dev/null 2>&1 || [ ! -f "$PFH/pf_harness_args.py" ] || { say "ERROR the harness rejects: $TAIL"; finish 2; }
( cd "$H" && timeout -k 100 2900 "$PY" tools/pancake/abtest.py "$SPEC" $TAIL --out "$QR/q4base-$STAMP.jsonl" > "$QR/q4base-$STAMP.stdout" 2>&1 ); arc=$?
say "abtest rc=$arc (124 = the 45 min budget ended it)"
[ -s "$LOG" ] || { say "ERROR no engine log lines: abtest failed before an engine started (see $QR/q4base-$STAMP.stdout)"; finish 7; }
"$PY" -I "$Q/q4_sum.py" base "$LOG" "$EXE" > "$QR/q4base-$STAMP.summary" 2>&1; src=$?
cut -c1-300 "$QR/q4base-$STAMP.summary" | tee -a "$QR/q4base.log"
NS=$(grep -c "^START " "$QR/q4base-$STAMP.summary"); WANT=$(echo "$ARMS" | tr ',' '\n' | grep -c .); [ "${PREREAD:-0}" = 1 ] && WANT=$(echo "$ARMS" | tr ',' '\n' | grep -v "^late$" | grep -c .)
if [ "${PREREAD:-0}" = 1 ]; then "$PY" -I "$PFH/pf_verdict.py" "$QR/q4base-$STAMP.jsonl" --pack q4-iq4xs --file "$R/noise-floor.json" --mode "$([ -n "${LEAN_BLOCK:-}" ] && echo block || echo screen1)" --out "$QR/q4base-$STAMP.pfverdict.txt" 2>&1 | tee -a "$QR/q4base.log"; fi
[ "$NS" -ge "$WANT" ] || say "WARN only $NS of $WANT arms started (budget cut): re-run with Q4_ARMS naming the missing ones"
say "free: hdd $(free_gib "$HDDROOT_MNT") GiB, nvme $(free_gib "$NVME") GiB"
[ "$src" = 0 ] && { [ "$arc" = 0 ] || [ "$arc" = 124 ]; } && finish 0
[ "$src" != 0 ] && finish "$src"
finish 7
