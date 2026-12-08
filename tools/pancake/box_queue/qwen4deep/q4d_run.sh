#!/bin/sh
# q4d_run.sh KIND (stages q4dnan q4dspec q4dminp q4dple q4dfp8 q4dprof q4dhlt): ONE harness run on the q4l build, ROCm 10.2, stock v0.2.27 + the one switch per arm.  PC-written 2026-12-05, NOT RUN.
#   nan   engine-stability diagnosis (NaN / launch failures), 5 arms x 1 start, tier screen             cap 2400 s   writes results/q4d/safe.env (Q4D_RESERVE) for the later stages
#   spec  MTP width K = 2 / 3 / 4 (verify-window cap 4 rows), tier confirm --reps 6 --block 2            cap 3000 s   3 starts per arm, A B C C B A A B C
#   minp  --spec-min-p 0.3 / 0.5 / 0.7 per-request overrides in ONE shared start, tier screen            cap 1500 s
#   ple   PLE lock: policy default (lock) / --ple-io mmap / --ple-io ram [/ direct: Q4D_PLE_DIRECT=1], confirm   cap 3000 s
#   fp8   stock build vs build-q4l-nofp8-102 (needs stage q4dmkfp8), confirm                              cap 2700 s
#   prof  prefill GPU time by phase + decode GPU stages (STRATA_PREFILL_TIMING / STRATA_VERIFY_PROFILE), screen   cap 2400 s   writes results/q4d/q4dprof.verdict (the 10% kill rule)
#   hlt   hipBLASLt table on / off (needs q4dprof VERDICT=GO and stage q4dtune), confirm                  cap 2700 s
# Env knobs (all optional): Q4D_K (MTP window for ple / fp8 / hlt / minp / prof, default 3), Q4D_RESERVE (--vram-reserve-mib for all arms; default from results/q4d/safe.env, else the preset's 512),
#   Q4D_EXE (binary, default build-q4l-102/strata), Q4D_PLE_DIRECT=1, Q4D_MINP=0.3,0.7, Q4D_HARNESS (tree with tools/pancake/abtest.py, default $D/pos27wt).
# Guards (nothing started): q4make.rc / q4proof.rc 0, binary present, harness tree present, nvme floor 25 GiB, HDD keep 30 GiB, box not busy (rc 3).  No STRATA_* env is set by the stage except the arm's own (prof / hlt).
# After the run q4d_sum.py prints health per engine start (non-finite, fatal GPU error, driver pauses, PLE state, hit rate) and per-arm tables; the last line is Q4D_VERDICT.
# rc: 0 | 2 inputs | 3 floors / busy | 7 abtest produced no usable data.  Last line Q4D_DONE rc=N.
set -u
KIND=${1:-}
case "$KIND" in nan|spec|minp|ple|fp8|prof|hlt) ;; *) echo "usage: q4d_run.sh nan|spec|minp|ple|fp8|prof|hlt"; exit 2;; esac
STAGE=q4d$KIND
. "${Q4D_Q:-${Q4D_D:-/home/dan/clone-of-d/pancake-box/leads-test}/q4d}/q4d_common.sh"
H=${Q4D_HARNESS:-$D/pos27wt}
EXEB=${Q4D_EXE:-$EXE}
# the later stages follow the q4dfp8 winner: results/q4d/exe.choice names the build without STRATA_KV_FP8 when it won by >= 3% on short AND edit (q4d_sum.py fp8); never for nan / fp8 themselves
if [ -z "${Q4D_EXE:-}" ] && [ "$KIND" != nan ] && [ "$KIND" != fp8 ] && [ -s "$QR/exe.choice" ]; then EXEB=$(head -1 "$QR/exe.choice"); fi
need_nvme; need_hdd 1
busy && { say "ERROR box busy"; finish 3; }
need_rc q4make; need_rc q4proof
[ -x "$EXEB" ] || { say "ERROR no binary $EXEB"; finish 2; }
[ -f "$H/tools/pancake/abtest.py" ] || { say "ERROR no harness tree $H"; finish 2; }
ROUTE=$(cat "$Q/mtp_route.txt" 2>/dev/null)
case "$ROUTE" in bf16|sc) :;; *) say "ERROR no valid $Q/mtp_route.txt"; finish 2;; esac
PRE=$Q/gen/q4-preset-base-$ROUTE.json; [ -f "$PRE" ] || PRE=$Q/gen/q4-preset-proof-$ROUTE.json
[ -f "$PRE" ] || { say "ERROR no base preset in $Q/gen (stage q4base / q4proof writes it)"; finish 2; }
TABARG=""
case "$KIND" in
  fp8) need_rc q4dmkfp8; [ -x "$Q4D_NOFP8_EXE" ] || { say "ERROR no $Q4D_NOFP8_EXE"; finish 2; };;
  hlt) need_rc q4dtune; grep -q "VERDICT=GO" "$QR/q4dprof.verdict" 2>/dev/null || { say "ERROR $QR/q4dprof.verdict is not GO: the owner kill rule (dense share < 10%) says the rows are dead"; finish 2; }
       [ -s "$Q4D_TABLE" ] || { say "ERROR no table $Q4D_TABLE"; finish 2; }; TABARG="--table $Q4D_TABLE";;
esac
RES=${Q4D_RESERVE:-}
if [ -z "$RES" ] && [ "$KIND" != nan ] && [ -f "$QR/safe.env" ]; then RES=$(sed -n 's/^Q4D_RESERVE=//p' "$QR/safe.env" | head -1); fi
RES=${RES:-0}
case "$KIND" in
  nan)  CAP=2400; TIERNAME=screen;;
  minp) CAP=1500; TIERNAME=screen;;
  prof) CAP=2400; TIERNAME=screen;;
  spec) CAP=3000; TIERNAME=confirm;;
  ple)  CAP=3000; TIERNAME=confirm;;
  fp8)  CAP=2700; TIERNAME=confirm;;
  hlt)  CAP=2700; TIERNAME=confirm;;
esac
GEN=$Q4D/gen; mkdir -p "$GEN"
export PATH=$ROCM/bin:$PATH LD_LIBRARY_PATH=$ROCM/lib ROCM_PATH=$ROCM HIP_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 ABTEST_PYTHON=$PY ABTEST_PREREAD=0 TMPDIR=$D/tmp
mkdir -p "$TMPDIR"
STAMP=$(date +%Y%m%d-%H%M%S)
LOG=$QR/q4d$KIND-$STAMP.engine.log; : > "$LOG"
# shellcheck disable=SC2086
SPEC=$("$PY" -I "$Q4D/q4d_spec.py" "$KIND" --preset "$PRE" --out-dir "$GEN" --log "$LOG" --exe "$EXEB" --exe-nofp8 "$Q4D_NOFP8_EXE" --k "${Q4D_K:-3}" --reserve "$RES" --minp "${Q4D_MINP:-0.3,0.7}" ${Q4D_PLE_DIRECT:+--ple-direct} $TABARG) || { say "ERROR q4d_spec.py failed"; finish 2; }
SIG=${SPEC%.json}.sig.json
{ echo "Q4D_HEADER kind=$KIND stamp=$STAMP tier=$TIERNAME k=${Q4D_K:-3} reserve=$RES route=$ROUTE"
  echo "binary=$EXEB sha256=$(sha256sum "$EXEB" | cut -d' ' -f1) head=$(head -1 "$R/q4make-head.txt" 2>/dev/null)"
  echo "spec=$SPEC harness=$H ($(git -C "$H" log --oneline -1 2>/dev/null))"
  echo "rocm=$ROCM memlock_kb=$(ulimit -l) hdd_free_gib=$(free_gib "$HDDROOT_MNT") nvme_free_gib=$(free_gib "$NVME")"; } | tee "$QR/q4d$KIND-$STAMP.header"
( cd "$H" && "$PY" tools/pancake/spec_lint.py --dir "$GEN" --quiet > "$QR/q4d$KIND-$STAMP.lint" 2>&1 ); lrc=$?
say "spec_lint rc=$lrc (0 = clean; $(tail -1 "$QR/q4d$KIND-$STAMP.lint" | cut -c1-120))"
[ "$lrc" -le 1 ] || say "WARN spec_lint usage error: continue (the harness validates the spec itself)"
say "abtest start $(date +%T) tier=$TIERNAME (timeout $CAP s)"
# the two literal invocations (preflight pf_stage parses each one with the harness's own argparse)
if [ "$TIERNAME" = screen ]; then
  ( cd "$H" && timeout -k 100 "$CAP" "$PY" tools/pancake/abtest.py "$SPEC" --tier screen --reps 1 --retries 0 --out "$QR/q4d$KIND-$STAMP.jsonl" > "$QR/q4d$KIND-$STAMP.stdout" 2>&1 ); arc=$?
else
  ( cd "$H" && timeout -k 100 "$CAP" "$PY" tools/pancake/abtest.py "$SPEC" --tier confirm --reps 6 --block 2 --outlier robust --no-early-stop --retries 0 --out "$QR/q4d$KIND-$STAMP.jsonl" > "$QR/q4d$KIND-$STAMP.stdout" 2>&1 ); arc=$?
fi
say "abtest rc=$arc (124 = the cap ended it)"
[ -s "$LOG" ] || { say "ERROR no engine log lines: abtest failed before an engine started (see $QR/q4d$KIND-$STAMP.stdout)"; finish 7; }
EXTRA=""
[ "$KIND" = nan ] && { [ -f "$QR/safe.env" ] && cp -p "$QR/safe.env" "$QR/safe.env.bak-$STAMP"; EXTRA="--safe-env $QR/safe.env"; }
[ "$KIND" = prof ] && EXTRA="--verdict $QR/q4dprof.verdict"
[ "$KIND" = fp8 ] && EXTRA="--exe-choice $QR/exe.choice"
# shellcheck disable=SC2086
"$PY" -I "$Q4D/q4d_sum.py" "$KIND" "$SIG" "$QR/q4d$KIND-$STAMP.jsonl" "$LOG" --tier "$TIERNAME" $EXTRA > "$QR/q4d$KIND-$STAMP.summary" 2>&1; src=$?
cut -c1-260 "$QR/q4d$KIND-$STAMP.summary" | tee -a "$QR/q4d$KIND.log"
say "free: hdd $(free_gib "$HDDROOT_MNT") GiB, nvme $(free_gib "$NVME") GiB"
[ "$src" = 0 ] && { [ "$arc" = 0 ] || [ "$arc" = 124 ]; } && finish 0
[ "$src" != 0 ] && finish "$src"
finish 7
