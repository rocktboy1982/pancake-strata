#!/bin/sh
# q4_proof.sh (stage q4proof): the MTP acceptance proof.  PC-written 2026-12-05, NOT RUN.
# For each drafter runtime that q4prep built (route A = bf16 = upstream default first, then route B = sidecar): ONE engine start of Qwen4-35B-A3B UD-IQ4_XS on the q4l build (spec 3), a short generation
# (our harness, tier screen, case short = 2 requests), then q4_sum.py judges the engine log:
#   * the 'engine started: <exe>' line must name $D/build-q4l-102/strata (rc 7 otherwise),
#   * 'drafts accepted A of O' with O > 0 AND A > 0 (the #7852 class: acceptance 0 on gfx1100 before da92a291e, which is in v0.2.27) else VOID rc 6,
#   * the PLE mode line(s) are printed; a start whose PLE table sits on the HDD with direct reads (rotational-disk / slow-probe warning and no residency-policy line) is redone ONCE with --ple-io ram (recorded),
#   * label strong (A minus the lookup/suffix counters > 0) or weak (lookup drafts could explain A: UNVERIFIED counter semantics).
# Writes $D/q4/mtp_route.txt (bf16|sc), $D/q4/ple_io.txt (empty|ram), $D/q4/proof_label.txt; results/q4/q4proof-ROUTE.{engine.log,jsonl,stdout,summary}.  Needs q4make rc 0 and q4prep rc 0.
# rc: 0 PASS | 2 inputs | 3 floors / busy | 6 VOID (no route shows accepted > 0) | 7 engine-started line missing or names another binary.  Last line: Q4PROOF_DONE rc=N.   ESTIMATE: 10-20 min (two cold starts; HDD loads 175-180 s MEASURED for other packs).
set -u
STAGE=q4proof
. "${Q4_Q:-${Q4_D:-/home/dan/clone-of-d/pancake-box/leads-test}/q4}/q4_common.sh"
H=${Q4_HARNESS:-$D/pos27wt}
need_nvme; need_hdd 1
busy && { say "ERROR box busy"; finish 3; }
for s in q4make q4prep; do [ "$(cat "$R/$s.rc" 2>/dev/null)" = 0 ] || { say "ERROR results/$s.rc is not 0"; finish 2; }; done
[ -x "$EXE" ] || { say "ERROR no $EXE"; finish 2; }
[ -f "$H/tools/pancake/abtest.py" ] && [ -d "$H/terminal/serve" ] || { say "ERROR no harness tree $H (abtest.py, terminal/serve)"; finish 2; }
[ -f "$Q/q4_spec.py" ] && [ -f "$Q/q4_sum.py" ] || { say "ERROR no q4_spec.py / q4_sum.py in $Q"; finish 2; }
GEN=$Q/gen; mkdir -p "$GEN"
export PATH=$ROCM/bin:$PATH LD_LIBRARY_PATH=$ROCM/lib ROCM_PATH=$ROCM HIP_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 ABTEST_PYTHON=$PY ABTEST_PREREAD=0 TMPDIR=$D/tmp
mkdir -p "$TMPDIR"
export Q4_D=$D Q4_HDDROOT=$HDDROOT Q4_EXE=$EXE
PLEIO=""; FINAL=6; src=6; : > "$Q/proof_label.txt"
for ROUTE in bf16 sc; do
  case $ROUTE in bf16) RT=$HDDROOT/mtp-rt;; sc) RT=$HDDROOT/mtp-rt-sc;; esac
  [ -f "$RT/dense.bin" ] || { say "route $ROUTE: no $RT/dense.bin (q4prep did not build it): skipped"; continue; }
  TRY=0
  while [ $TRY -lt 2 ]; do
    TRY=$((TRY + 1))
    LOG=$QR/q4proof-$ROUTE.engine.log; : > "$LOG"
    SPEC=$("$PY" -I "$Q/q4_spec.py" proof --route $ROUTE --out-dir "$GEN" --ple-io "$PLEIO" --log "$LOG") || { say "ERROR q4_spec.py failed"; finish 2; }
    say "route $ROUTE try $TRY ple_io='${PLEIO}': abtest $SPEC"
    ( cd "$H" && timeout -k 100 1800 "$PY" tools/pancake/abtest.py "$SPEC" --tier screen --out "$QR/q4proof-$ROUTE.jsonl" > "$QR/q4proof-$ROUTE.stdout" 2>&1 ); say "abtest rc=$?"
    "$PY" -I "$Q/q4_sum.py" proof "$LOG" "$EXE" > "$QR/q4proof-$ROUTE.summary" 2>&1; src=$?
    cat "$QR/q4proof-$ROUTE.summary" | cut -c1-300 | tee -a "$QR/q4proof.log"
    if [ -z "$PLEIO" ] && grep -q -E "rotational disk|measures slow" "$LOG" && ! grep -q -E "locked in RAM|residency policy" "$LOG"; then
      say "PLE table is read directly from the HDD (warning in the engine log): redoing this route once with --ple-io ram"; PLEIO=ram; continue
    fi
    break
  done
  if [ "$src" = 0 ]; then
    echo "$ROUTE" > "$Q/mtp_route.txt"; echo "$PLEIO" > "$Q/ple_io.txt"; grep -o "label=[a-z]*" "$QR/q4proof-$ROUTE.summary" | tail -1 > "$Q/proof_label.txt"
    say "Q4PROOF PASS route=$ROUTE ple_io='${PLEIO}' $(cat "$Q/proof_label.txt")"; finish 0
  fi
  FINAL=$src
  say "route $ROUTE did not pass (rc $src): $(tail -1 "$QR/q4proof-$ROUTE.summary" | cut -c1-200)"
done
say "Q4PROOF VOID: no drafter route shows 'drafts accepted' > 0 (last rc $FINAL): q4base must NOT run"
finish "$FINAL"
