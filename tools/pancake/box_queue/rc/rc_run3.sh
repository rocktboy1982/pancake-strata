#!/bin/sh
# rc_run3.sh nr PACK [--check]   stages rcsm-iq2xs / rcsm-iq3s: the VERY SMALL no-regression test of the release candidate head 4cf97b940 (L11 on in the shipped presets).  PC-written 2026-12-07, NOT RUN until the stage starts.
# Derived from rc_run2.sh (same guards / proof / rtp sampler); runs DIRECTLY (no rd_run, so no rd_patch walk: this dir has no $D/hl reference).  Arms pos rc (A B B A, 2 starts per side), cases short + edit decode,
# slow-load starts (< 0.8 GiB/s) discarded + redone once (--regime-all --regime-retries 1), verdict rc_sm_sum.py (speed -3% rule, text exactness, MUDDY rules).
set -u
. "${NB_N:-${NB_D:-/home/dan/clone-of-d/pancake-box/leads-test}/nb102}/nb_common.sh"
MODE=${1:-}; PACK=${2:-}; CHECK=0; [ "${3:-}" = "--check" ] && CHECK=1
[ "$MODE" = nr ] || { echo "usage: rc_run3.sh nr iq2xs|iq3s [--check]"; exit 2; }
case "$PACK" in iq2xs|iq3s) ;; *) echo "unknown pack (iq2xs iq3s)"; exit 2;; esac
STAGE=rcsm-$PACK; RCNAME=$STAGE
PY=${NB_PY:-python3}; RCD=$D/rc
DATA=${NB_DATA:-/home/dan/clone-of-d/Strata-data}; NVME=${NB_NVME:-/home/dan/clone-of-d}
RCX=$D/build-rc27-102/strata; POS=$D/build-pos27-102/strata
[ "$(cat "$R/nbmake-rc27-102.rc" 2>/dev/null)" = 0 ] && [ "$(cat "$R/nbmake-rc27b-102.rc" 2>/dev/null)" = 0 ] || { say "ERROR nbmake-rc27-102 / nbmake-rc27b-102 is not rc 0"; finish 2; }
for e in "$RCX" "$POS"; do [ -x "$e" ] || { say "ERROR binary $e missing"; finish 2; }; done
[ "$(sha256sum "$RCX" | cut -d' ' -f1)" != "$(sha256sum "$POS" | cut -d' ' -f1)" ] || { say "ERROR rc and pos are one binary"; finish 2; }
EXPS="--expect $RCX --expect $POS"
[ -f "$D/env-rc27-102.sh" ] || { say "ERROR no $D/env-rc27-102.sh"; finish 2; }
set +u; . "$D/env-rc27-102.sh" || finish 1; set -u
[ "$LD_LIBRARY_PATH" != "${LD_LIBRARY_PATH#/opt/rocm/core-10.2/lib}" ] && [ "${STRATA_ROCM_ROOT:-}" = /opt/rocm/core-10.2 ] || { say "ERROR the environment is not core-10.2 after env-rc27-102.sh"; finish 2; }
PY=${ABTEST_PYTHON:-$PY}; TREE=$D/rc27wt
[ "$(git -C "$TREE" rev-parse HEAD)" = 4cf97b9406045146c3474501dde03331fc2f70f4 ] || { say "ERROR rc27wt HEAD is not 4cf97b940"; finish 2; }
[ "$(git -C "$TREE" rev-parse HEAD)" = "$(cat "$D/nb/rc27.head")" ] || { say "ERROR $TREE HEAD is not $D/nb/rc27.head"; finish 2; }
grep -q "def rocm_root_for_config" "$TREE/tools/pancake/abtest.py" && grep -q "def neutralise_stale_table" "$TREE/tools/pancake/abtest.py" || { say "ERROR the harness of $TREE lacks harn102 P1 / P2"; finish 2; }
need_floor "$NVME"; [ $CHECK = 1 ] || { busy && { say "ERROR box busy"; finish 3; }; }
case "$PACK" in
  iq3s) s1=$(ls "$DATA"/models/IQ3_S/*-00001-of-00002.gguf 2>/dev/null | head -1); [ -n "$s1" ] && [ ! -L "$s1" ] && [ -d "$DATA/packs/iq3_s" ] || { say "ERROR IQ3_S shard 1 missing or parked / no pack dir"; finish 2; }; BASEP=configs/pancake/flashnext-iq3_s-v0224-pancake-iq3-hip.json;;
  iq2xs) s1=$(ls "$DATA"/models/IQ2_XS/*-00001-of-00002.gguf 2>/dev/null | head -1); [ -n "$s1" ] && [ ! -L "$s1" ] && [ -d "$DATA/packs/iq2_xs" ] || { say "ERROR IQ2_XS shard 1 missing or parked / no pack dir"; finish 2; }; BASEP=configs/pancake/flashnext-iq2_xs-v0224-pancake-exact-hip.json;;
esac
[ -f "$TREE/$BASEP" ] || { say "ERROR preset $BASEP missing in $TREE"; finish 2; }
grep -q '"STRATA_HIP_RAW_BUFFER_WEIGHTS": "2"' "$TREE/$BASEP" || { say "ERROR the shipped preset $BASEP does not carry STRATA_HIP_RAW_BUFFER_WEIGHTS=2 (tree not at the L11 head?)"; finish 2; }
mkdir -p "$R/rc-spec"; SPEC=$R/rc-spec/$STAGE.json
"$PY" -I "$RCD/rc_specs3.py" "$PACK" --pos "$POS" --rc "$RCX" --out "$SPEC" --reps 2 || finish 2
cd "$TREE" || finish 2
cp "$SPEC" "bench/specs/$STAGE.json" || { say "ERROR copy spec"; finish 2; }
[ ! -s "$R/$STAGE.jsonl" ] || { mv "$R/$STAGE.jsonl" "$R/$STAGE.jsonl.partial-$(date +%m%d-%H%M%S)" && say "NOTE moved an existing $R/$STAGE.jsonl aside (never deleted)" || { say "ERROR cannot move $R/$STAGE.jsonl aside"; finish 2; }; }
CMD="$PY tools/pancake/abtest.py bench/specs/$STAGE.json --tier confirm --reps 2 --no-early-stop --regime-all --regime-prefill-min 0 --regime-retries 1 --regime-pause 10 --out $R/$STAGE.jsonl"
if [ $CHECK = 1 ]; then say "check ok $STAGE: $CMD"; echo "RC_RUN_CHECK ok"; exit 0; fi
[ $PACK = iq3s ] && export CAP=58G
CAPS=${RC_CAP_S:-1800}; MARK=$NR/$STAGE.start; : > "$MARK"
rtp_start "$NR/$STAGE.rtp"
sha1sum "$RCX" "$POS" > "$R/$STAGE.exe.sha1" 2>&1
timeout -k 60 "$CAPS" $CMD > "$R/$STAGE.stdout" 2>&1; rc=$?
rtp_stop
echo $rc > "$R/$STAGE.rc.run"; say "run rc=$rc (124 = the cap of $CAPS s cut the run)"
sha1sum "$RCX" "$POS" >> "$R/$STAGE.exe.sha1" 2>&1
[ "$(cut -d' ' -f1 "$R/$STAGE.exe.sha1" | sort | uniq -c | awk '$1!=2' | wc -l | tr -d ' ')" = 0 ] || say "WARN a binary changed during the run"
"$PY" -I "$RCD/rc_sm_sum.py" "$R/$STAGE.jsonl" > "$R/$STAGE.summary.txt" 2>&1; tee -a "$NR/rcrun.log" < "$R/$STAGE.summary.txt"
"$PY" -I "$N/rd_proof.py" --results "$R" --since "$MARK" $EXPS --require-all --build-root "$D" --runtime-version 100500 --out "$NR/$STAGE.proof.txt"; prc=$?
tail -1 "$NR/$STAGE.proof.txt" | tee -a "$NR/rcrun.log"
rtp_verdict "$NR/$STAGE.rtp" | tee -a "$NR/$STAGE.proof.txt" "$NR/rcrun.log"
rtpv=$(tail -1 "$NR/$STAGE.proof.txt"); case "$rtpv" in "RT_PROOF BAD"*) prc=7;; esac
nroot=$(grep -a -c "ROCM_ROOT /opt/rocm/core-10.2" "$R/$STAGE.stdout"); say "ROCM_ROOT proof lines in the stdout: $nroot (expect >= 4: one per engine start)"
[ "$nroot" -ge 4 ] || { say "PROOF: fewer than 4 ROCM_ROOT lines: the arms may not have run on core-10.2 (VOID)"; prc=7; }
[ $prc -eq 0 ] || { say "PROOF not ok: the run is VOID (see $NR/$STAGE.proof.txt)"; [ $rc -eq 0 ] && rc=7; }
echo "RC_RUN_DONE stage=$STAGE rc=$rc"; finish $rc
