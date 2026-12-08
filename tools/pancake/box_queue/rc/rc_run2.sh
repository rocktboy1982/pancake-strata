#!/bin/sh
# rc_run2.sh (copy of rc_run.sh with RC_SFX and the head 4cf97b940 guard) nr|cmp PACK [--check]   (stages rcnr-PACK; rccmp-PACK is NOT installed)   PC-written 2026-12-06, rewritten 2026-12-07 on the pattern of nb102/nb_trio.sh, NOT RUN until the stage starts.
# Run DIRECTLY (no rd_run shim: a stage that compares two binaries would trip the shim's one-binary watchdog / proof):   sh $D/rc/rc_run.sh nr iq2xs
# nr  = NO-REGRESSION: build-pos27-102 (positives-v0227, the build the box already verified) vs build-rc27-102 (the release candidate), same preset/env/args, default path, confirm tier (position-balanced = A B B A
#       with 2 starts per arm), warmup start first (pos binary, not judged), the pos binary again as arm rc-pos-late (drift control); fast-regime rows only; verdict rc_nr_sum.py: RC_VERDICT ok|REGRESS|MUDDY|NODATA.
# PROOF (as nb_trio.sh): rd_proof.py over the logs of this stage: BOTH binaries must have started and no other (MISSING / BAD = VOID, rc 7); rtp sampler of /proc maps (every ROCm library under core-10.2); hipBLASLt version lines.
# PACKS: iq2xs iq3s q36 orn.  (q20 is not a pack: shard parked on the HDD; the copy back needs more free disk than the 25 GiB floor allows.)  Harness tree = $D/rc27wt (committed positives harness + harn102 P1/P2, made by nbmake-rc27-102).
# cmp = FINAL COMPARISON (not installed; owner decides): old positives (RC_OLD_EXE, default $D/build-OLDTAG-102/strata) vs stock v0.2.27 vs rc.
# Guards: nbmake-rc27-102 rc 0; the exes exist and differ; disk >= 25 GiB; box not busy; model files real (not parked); never overwrites a jsonl (an old one is moved aside).  --check: guards + spec + command, starts nothing.
set -u
. "${NB_N:-${NB_D:-/home/dan/clone-of-d/pancake-box/leads-test}/nb102}/nb_common.sh"
MODE=${1:-}; PACK=${2:-}; CHECK=0; [ "${3:-}" = "--check" ] && CHECK=1
case "$MODE" in nr|cmp) ;; *) echo "usage: rc_run.sh nr|cmp iq2xs|iq3s|q36|orn [--check]"; exit 2;; esac
case "$PACK" in iq2xs|iq3s|q36|orn) ;; *) echo "unknown pack (iq2xs iq3s q36 orn)"; exit 2;; esac
STAGE=rc$MODE-$PACK${RC_SFX:-}; RCNAME=$STAGE   # rc_run2.sh: RC_SFX=2 names the re-run on the rebuilt head 4cf97b940 (rcnr-iq2xs2 / rcnr-iq3s2); the old rcnr-iq2xs / rcnr-iq3s results (head 168f48919) stay untouched
PY=${NB_PY:-python3}; RCD=$D/rc
DATA=${NB_DATA:-/home/dan/clone-of-d/Strata-data}; NVME=${NB_NVME:-/home/dan/clone-of-d}
RCX=$D/build-rc27-102/strata; POS=$D/build-pos27-102/strata; STOCK=$D/build-up27-102/strata
OLDTAG=${RC_OLD_TAG:-p24}; OLD=${RC_OLD_EXE:-$D/build-$OLDTAG-102/strata}
[ "$(cat "$R/nbmake-rc27-102.rc" 2>/dev/null)" = 0 ] || { say "ERROR nbmake-rc27-102 is not rc 0"; finish 2; }
for e in "$RCX" "$POS"; do [ -x "$e" ] || { say "ERROR binary $e missing"; finish 2; }; done
[ "$RCX" != "$POS" ] && [ "$(sha256sum "$RCX" | cut -d' ' -f1)" != "$(sha256sum "$POS" | cut -d' ' -f1)" ] || { say "ERROR rc and pos are one binary"; finish 2; }
EXPS="--expect $RCX --expect $POS"
if [ $MODE = cmp ]; then for e in "$OLD" "$STOCK"; do [ -x "$e" ] || { say "ERROR binary $e missing"; finish 2; }; done; EXPS="--expect $RCX --expect $OLD --expect $STOCK"
  say "old positives tree head: $(git -C $D/${OLDTAG}wt log --oneline -1 2>/dev/null || echo 'tree not found: UNVERIFIED which commit the old binary is')"; fi
[ -f "$D/env-rc27-102.sh" ] || { say "ERROR no $D/env-rc27-102.sh (written by nbmake-rc27-102)"; finish 2; }
set +u; . "$D/env-rc27-102.sh" || finish 1; set -u            # cd rc27wt, ROCm 10.2 + STRATA_ROCM_ROOT, ABTEST_PYTHON
[ "$LD_LIBRARY_PATH" != "${LD_LIBRARY_PATH#/opt/rocm/core-10.2/lib}" ] && [ "${STRATA_ROCM_ROOT:-}" = /opt/rocm/core-10.2 ] || { say "ERROR the environment is not core-10.2 after env-rc27-102.sh"; finish 2; }
PY=${ABTEST_PYTHON:-$PY}; TREE=$D/rc27wt
[ "$(git -C "$D/rc27wt" rev-parse HEAD)" = 4cf97b9406045146c3474501dde03331fc2f70f4 ] || { say "ERROR rc27wt HEAD is not 4cf97b940 (rc_run2 verifies the rebuilt head only)"; finish 2; }
[ "$(git -C "$TREE" rev-parse HEAD)" = "$(cat "$D/nb/rc27.head")" ] || { say "ERROR $TREE HEAD is not $D/nb/rc27.head"; finish 2; }
grep -q "def rocm_root_for_config" "$TREE/tools/pancake/abtest.py" && grep -q "def neutralise_stale_table" "$TREE/tools/pancake/abtest.py" || { say "ERROR the harness of $TREE lacks harn102 P1 / P2"; finish 2; }
need_floor "$NVME"; [ $CHECK = 1 ] || { busy && { say "ERROR box busy"; finish 3; }; }
case "$PACK" in
  iq3s) s1=$(ls "$DATA"/models/IQ3_S/*-00001-of-00002.gguf 2>/dev/null | head -1); [ -n "$s1" ] && [ ! -L "$s1" ] && [ -d "$DATA/packs/iq3_s" ] || { say "ERROR IQ3_S shard 1 missing or parked / no pack dir"; finish 2; };;
  iq2xs) s1=$(ls "$DATA"/models/IQ2_XS/*-00001-of-00002.gguf 2>/dev/null | head -1); [ -n "$s1" ] && [ ! -L "$s1" ] && [ -d "$DATA/packs/iq2_xs" ] || { say "ERROR IQ2_XS shard 1 missing or parked / no pack dir"; finish 2; };;
  q36) [ -f /home/dan/clone-of-d/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf ] && [ ! -L /home/dan/clone-of-d/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf ] || { say "ERROR the Qwen3.6 gguf is missing or a symlink"; finish 2; };;
  orn) [ -f "$DATA/models-new/ornith-Q4_K_M/Ornith-1.5-35B-Q4_K_M.gguf" ] && [ ! -L "$DATA/models-new/ornith-Q4_K_M/Ornith-1.5-35B-Q4_K_M.gguf" ] || { say "ERROR the Ornith gguf is missing or a symlink"; finish 2; };;
esac
case "$PACK" in iq2xs|iq3s) BASEP=configs/pancake/flashnext-iq2_xs-v0223-stock-hip.json;; *) BASEP=configs/pancake/qwen36-ud-q4_k_xl-q36-box.json;; esac
[ -f "$TREE/$BASEP" ] || { say "ERROR preset $BASEP missing in $TREE"; finish 2; }
mkdir -p "$R/rc-spec"; SPEC=$R/rc-spec/$STAGE.json
if [ $MODE = nr ]; then "$PY" -I "$RCD/rc_specs.py" nr "$PACK" --pos "$POS" --rc "$RCX" --out "$SPEC" --reps 2 || finish 2
else "$PY" -I "$RCD/rc_specs.py" cmp "$PACK" --old "$OLD" --stock "$STOCK" --pos "$POS" --rc "$RCX" --out "$SPEC" --reps 3 || finish 2; fi
cd "$TREE" || finish 2
cp "$SPEC" "bench/specs/$STAGE.json" || { say "ERROR copy spec"; finish 2; }
[ ! -s "$R/$STAGE.jsonl" ] || { mv "$R/$STAGE.jsonl" "$R/$STAGE.jsonl.partial-$(date +%m%d-%H%M%S)" && say "NOTE moved an existing $R/$STAGE.jsonl aside (never deleted)" || { say "ERROR cannot move $R/$STAGE.jsonl aside"; finish 2; }; }
PMIN=${RC_PMIN:-1000}; case "$PACK" in q36) PMIN=400;; orn) PMIN=40;; esac
REPS=2; [ $MODE = cmp ] && REPS=3
CMD="$PY tools/pancake/abtest.py bench/specs/$STAGE.json --tier confirm --reps $REPS --no-early-stop --regime-all --regime-prefill-min $PMIN --regime-retries 2 --regime-pause 10 --out $R/$STAGE.jsonl"
if [ $CHECK = 1 ]; then say "check ok $STAGE: $CMD"; echo "RC_RUN_CHECK ok"; exit 0; fi
[ $PACK = iq3s ] && export CAP=58G
CAPS=${RC_CAP_S:-5400}; MARK=$NR/$STAGE.start; : > "$MARK"
rtp_start "$NR/$STAGE.rtp"
sha1sum "$RCX" "$POS" > "$R/$STAGE.exe.sha1" 2>&1
timeout -k 60 "$CAPS" $CMD > "$R/$STAGE.stdout" 2>&1; rc=$?
rtp_stop
echo $rc > "$R/$STAGE.rc.run"; say "abtest rc=$rc (124 = the cap of $CAPS s cut the run)"
sha1sum "$RCX" "$POS" >> "$R/$STAGE.exe.sha1" 2>&1
[ "$(cut -d' ' -f1 "$R/$STAGE.exe.sha1" | sort | uniq -c | awk '$1!=2' | wc -l | tr -d ' ')" = 0 ] || say "WARN a binary changed during the run"
grep -a -i -E "verdict|PROMOTE|MUDDY|DRIFT|PROOF PROBLEM|INERT" "$R/$STAGE.stdout" | tail -12 | tee -a "$NR/rcrun.log"
"$PY" -I "$RCD/rc_nr_sum.py" "$R/$STAGE.jsonl" "$MODE" > "$R/$STAGE.summary.txt" 2>&1; tee -a "$NR/rcrun.log" < "$R/$STAGE.summary.txt"
# shellcheck disable=SC2086
"$PY" -I "$N/rd_proof.py" --results "$R" --since "$MARK" $EXPS --require-all --build-root "$D" --runtime-version 100500 --out "$NR/$STAGE.proof.txt"; prc=$?
tail -1 "$NR/$STAGE.proof.txt" | tee -a "$NR/rcrun.log"
rtp_verdict "$NR/$STAGE.rtp" | tee -a "$NR/$STAGE.proof.txt" "$NR/rcrun.log"
rtpv=$(tail -1 "$NR/$STAGE.proof.txt"); case "$rtpv" in "RT_PROOF BAD"*) prc=7;; esac
nroot=$(grep -a -c "ROCM_ROOT /opt/rocm/core-10.2" "$R/$STAGE.stdout"); say "ROCM_ROOT proof lines in the stdout: $nroot (iq packs expect >= 5: one per engine start)"
case "$PACK" in iq2xs|iq3s) [ "$nroot" -ge 5 ] || { say "PROOF: fewer than 5 ROCM_ROOT lines: the arms may not have run on core-10.2 (VOID)"; prc=7; };; esac
[ $prc -eq 0 ] || { say "PROOF not ok: the run is VOID (see $NR/$STAGE.proof.txt)"; [ $rc -eq 0 ] && rc=7; }
echo "RC_RUN_DONE stage=$STAGE rc=$rc"; finish $rc
