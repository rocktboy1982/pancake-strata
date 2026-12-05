#!/bin/sh
# nb102 PATCH (vs nb/nb_trio.sh): THE TRIO RUNS ON ROCm 10.2 ONLY (owner 2026-12-05): stock = build-up27-102, positives = build-pos27-102, dev = build-dev27-102 (same recipe: p102_make with the 10.0 sibling's options), env = env-pos27-102.sh
#   (10.2 libs + STRATA_ROCM_ROOT), the arms also carry STRATA_ROCM_ROOT / ROCM_PATH in their env, the harness of pos27wt must carry the STRATA_ROCM_ROOT patch (stage nbprep102 applies it; refused here when it is missing: without it the
#   harness would put core-10.0 first on the library path and every arm would run the 10.2 binary on the 10.0 runtime).  RUNTIME PROOF: /proc/PID/maps sampler (rtp_*) + the 'ROCM_ROOT /opt/rocm/core-10.2' proof lines + the hipBLASLt table lines of every engine log.
#   THE hipBLASLt TABLE (what the 10.2 runtime changes): all three engines find <exe dir>/tuning/ themselves; stock loads ITS OWN table (tag file, 32 rows, key 100500), positives and dev load the 73-row table (a member of the positives).  The trio therefore measures
#   binary AND table together, as shipped; the table lines of each arm are printed in the proof (stock 32 rows, pos / dev 73 rows).  An isolating arm (pos with STRATA_HIPBLASLT_TUNING = the stock file) is NOT in this stage (one follow-up per feature).
# LEAN (owner 2026-12-05, PREREAD=1): no warmup start, no late arms (stock-late and abtest's base-late), pack pre-read (pf_preread.sh) before the run, verdict from the stored noise floor (pf_verdict.py);
#   LEAN_BLOCK=K (4..6) = tier confirm with K passes per start, 2 starts per arm (A B C C B A, the ABBA order is the drift control).  Without PREREAD=1 this file behaves as nb102/nb_trio.sh.
#   The old CMD's '--outlier robust' with '--tier screen' was rejected by abtest (rc 2); the nb102 copy had already dropped it, and block mode uses it only with the confirm tier.
# nb_trio.sh iq2xs|iq3s [--check]   (stages nbtrio-iq2xs, nbtrio-iq3s)   PC-written 2026-12-05, NOT RUN on the box.
# THE NO-REGRESSION TRIO: stock upstream v0.2.27 (build-up27) vs positives-v0227 (build-pos27) vs dev-v0227 (build-dev27), ONE binary each, default path, same preset and the same environment on every arm;
# only the binary differs, so the verdict answers 'did our merge cost the default path anything'.  One screen per stack (IQ2_XS stack, IQ3_S stack), HARD CAP 2700 s (45 min) per stack.
# Arms (5 starts): warmup (pos27 binary, not judged), stock (BASE), pos, dev, stock-late (drift control: the base binary again at the end).  Cases short, edit, longdec32k, prefill on, 1 rep.
# Judge (nb_trio_sum.py): pos and dev each within +-5% of stock on every case (fast-regime rows), stock-late within 5% of stock, else MUDDY = rerun.  The abtest verdict lines are copied too.
# PROOF: rd_proof.py over the logs written by this stage: all THREE binaries must have started ('engine started: <exe>') and no other; MISSING / BAD = the screen is VOID.
# ESTIMATE (not measured): p27 package figure 20-25 min per stack for 4 arms, so 5 arms about 25-31 min; the cap (45 min) may cut the late arm: rc 124 = read what ran.
# Guards: three nbmake rc 0, nbtest rc recorded (WARN only), the three binaries differ, disk >= 25 GiB, box not busy, IQ3_S shard 1 a REAL file (not parked) + pack dir.
# Results: results/nbtrio-STACK.{jsonl,stdout,rc,exe.sha1,summary.txt}, results/nb/nbtrio.log.  --check: guards + spec + command line, starts nothing.  Never overwrites an existing jsonl (rc 2).
set -u
. "${NB_N:-${NB_D:-/home/dan/clone-of-d/pancake-box/leads-test}/nb102}/nb_common.sh"
TAGS=${1:-}; case "$TAGS" in iq2xs|iq3s) ;; *) echo "usage: nb_trio.sh iq2xs|iq3s [--check]"; exit 2;; esac
CHECK=0; [ "${2:-}" = "--check" ] && CHECK=1
STAGE=nbtrio-$TAGS; RCNAME=$STAGE
PY=${NB_PY:-python3}
CAPS=${NB_CAP_S:-2700}; PMIN=${NB_PMIN:-1000}
DATA=${NB_DATA:-/home/dan/clone-of-d/Strata-data}; NVME=${NB_NVME:-/home/dan/clone-of-d}
POS=$D/build-pos27-102/strata; DEVX=$D/build-dev27-102/strata; STOCK=$D/build-up27-102/strata
for t in up27-102 pos27-102 dev27-102; do [ "$(cat "$R/nbmake-$t.rc" 2>/dev/null)" = 0 ] || { say "ERROR nbmake-$t is not rc 0"; finish 2; }; done
say "NOTE no host-test result of the 10.2 trees is used here (the 10.0 nbtest result is void by owner decision; the GPU table parity stage is nbparity102)"
for t in up27-102 pos27-102 dev27-102; do [ -f "$D/build-$t/tuning/gfx1100-hipblaslt-100500.txt" ] || { say "ERROR build-$t/tuning/gfx1100-hipblaslt-100500.txt missing (nb_make 102 step)"; finish 2; }; done
say "tables: stock $(grep -v '^#' "$D/build-up27-102/tuning/gfx1100-hipblaslt-100500.txt" | grep -vc TUNING_V) rows, pos27 $(grep -v '^#' "$D/build-pos27-102/tuning/gfx1100-hipblaslt-100500.txt" | grep -vc TUNING_V) rows, dev27 $(grep -v '^#' "$D/build-dev27-102/tuning/gfx1100-hipblaslt-100500.txt" | grep -vc TUNING_V) rows"
for e in "$POS" "$DEVX" "$STOCK"; do [ -x "$e" ] || { say "ERROR binary $e missing"; finish 2; }; done
[ "$POS" != "$DEVX" ] && [ "$POS" != "$STOCK" ] && [ "$DEVX" != "$STOCK" ] || { say "ERROR two arms are one binary"; finish 2; }
set +u; . "$D/env-pos27-102.sh" || finish 1; set -u        # cd pos27wt, ROCm 10.2 + STRATA_ROCM_ROOT, ABTEST_PYTHON, harness functions
[ "$LD_LIBRARY_PATH" != "${LD_LIBRARY_PATH#/opt/rocm/core-10.2/lib}" ] && [ "${STRATA_ROCM_ROOT:-}" = /opt/rocm/core-10.2 ] || { say "ERROR the environment is not core-10.2 after env-pos27-102.sh"; finish 2; }
PY=${ABTEST_PYTHON:-$PY}; TREE=$D/pos27wt
[ -f "$TREE/tools/pancake/abtest.py" ] || { say "ERROR no abtest tool in $TREE"; finish 2; }
grep -q "def rocm_root_for_config" "$TREE/tools/pancake/abtest.py" && grep -q "def neutralise_stale_table" "$TREE/tools/pancake/abtest.py" || { say "ERROR the harness of $TREE lacks harn102 P1 (STRATA_ROCM_ROOT: else every arm runs on the 10.0 runtime) or P2 (the preset env STRATA_HIPBLASLT_TUNING of key 100401: else every arm runs without a table): stage nbprep102 / harn102.py first"; finish 2; }
need_floor "$NVME"
[ $CHECK = 1 ] || { busy && { say "ERROR box busy"; finish 3; }; }
BASEP=configs/pancake/flashnext-iq2_xs-v0223-stock-hip.json
[ -f "$TREE/$BASEP" ] || { say "ERROR preset $BASEP missing in $TREE"; finish 2; }
if [ $TAGS = iq3s ]; then
  s1=$(ls "$DATA"/models/IQ3_S/*-00001-of-00002.gguf 2>/dev/null | head -1)
  [ -n "$s1" ] && [ ! -L "$s1" ] || { say "ERROR IQ3_S shard 1 missing or a symlink (parked): unpark first"; finish 2; }
  [ -d "$DATA/packs/iq3_s" ] || { say "ERROR no $DATA/packs/iq3_s"; finish 2; }
else
  s1=$(ls "$DATA"/models/IQ2_XS/*-00001-of-00002.gguf 2>/dev/null | head -1)
  [ -n "$s1" ] && [ ! -L "$s1" ] || { say "ERROR IQ2_XS shard 1 missing or a symlink: unpark first"; finish 2; }
  [ -d "$DATA/packs/iq2_xs" ] || { say "ERROR no $DATA/packs/iq2_xs"; finish 2; }
fi
mkdir -p "$R/nbtrio-spec"; cd "$TREE" || finish 2
"$PY" - "$R/nbtrio-spec" "$POS" "$DEVX" "$STOCK" "$TAGS" <<'PYEOF' || { say "ERROR spec generation"; finish 2; }
import json, sys
out, pos, dev, stock, tag = sys.argv[1:6]
iq3 = tag == "iq3s"
BASE = "configs/pancake/flashnext-iq2_xs-v0223-stock-hip.json"      # the plain preset, no tuned flags: the same file on every arm
ENV0 = {"STRATA_DECODE_TIMING": "1", "STRATA_ROCM_ROOT": "/opt/rocm/core-10.2", "ROCM_PATH": "/opt/rocm/core-10.2", "STRATA_HIPBLASLT_TUNING": ""}   # nb102: the ROCm tree of every arm, explicit; TUNING emptied = the packaged table route of each binary (the preset names a 10.0-key table)
IQ3 = {"--pack": "<STRATA_DATA>/packs/iq3_s",
       "--native": "<STRATA_DATA>/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
       "--ple-gguf": "<STRATA_DATA>/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf"}
IQ3C = {"tokenizer": "<STRATA_DATA>/packs/iq3_s/tokenizer", "model_name": "qwen3.8-flash-next-iq3_s"}
def arm(exe):
    a = {"exe": exe, "env": dict(ENV0)}
    if iq3:
        a["args"] = dict(IQ3); a["config"] = dict(IQ3C)
    return a
arms = {"warmup": arm(pos), "stock": arm(stock), "pos": arm(pos), "dev": arm(dev), "stock-late": arm(stock)}
spec = {"base": BASE, "drift_check": True, "lossy": False, "prefill": True, "reps": 1, "cases": ["short", "edit", "longdec32k"],
        "note": "nb no-regression trio ON ROCm 10.2 (%s): stock v0.2.27 (build-up27-102, its own 32-row table) vs positives-v0227 (build-pos27-102, 73-row table) vs dev-v0227 (build-dev27-102, 73-row table), default path, same preset and env on every arm. Prepared 2026-12-05, NOT RUN." % tag,
        "stop": ["a start whose engine log has no 'engine started:' line of its own binary: INERT",
                 "more than two slow-regime redos in a row: stop and read the box",
                 "free disk on the nvme below 25 GiB at any time: stop the stage",
                 "judge fast-regime rows only; a stock-late row more than 5% off stock = MUDDY, rerun"],
        "proof": {}, "arms": arms}
json.dump(spec, open("%s/nbtrio-%s.json" % (out, tag), "w"), indent=1)
print("spec", tag, "arms", list(arms))
PYEOF
SPEC=$R/nbtrio-spec/nbtrio-$TAGS.json
PFH=${PF_HERE:-$D/pf}; LEANBLK=${LEAN_BLOCK:-0}; NARMS_START=5
if [ "${PREREAD:-0}" = 1 ]; then
  [ -f "$PFH/pf_lean.py" ] && [ -f "$PFH/pf_preread.sh" ] || { say "ERROR PREREAD=1 but $PFH/pf_lean.py / pf_preread.sh missing"; finish 2; }
  BARG=""; [ "$LEANBLK" != 0 ] && BARG="--block $LEANBLK"
  "$PY" "$PFH/pf_lean.py" spec "$SPEC" "$R/nbtrio-spec/nbtrio-$TAGS.lean.json" $BARG || { say "ERROR lean spec"; finish 2; }
  SPEC=$R/nbtrio-spec/nbtrio-$TAGS.lean.json; NARMS_START=3; [ "$LEANBLK" != 0 ] && NARMS_START=6
  "$PY" -I "$PFH/pf_noise.py" has "iq-$TAGS" --file "$R/noise-floor.json" || say "WARN no noise floor of pack iq-$TAGS for today (stage pfnoise-iq-$TAGS): the verdict will be UNJUDGED"
fi
cp "$SPEC" "bench/specs/nbtrio-$TAGS.json" || { say "ERROR copy spec"; finish 2; }
[ ! -s "$R/nbtrio-$TAGS.jsonl" ] || { mv "$R/nbtrio-$TAGS.jsonl" "$R/nbtrio-$TAGS.jsonl.partial-$(date +%m%d-%H%M%S)" && say "NOTE moved an existing $R/nbtrio-$TAGS.jsonl aside (a killed earlier run left it; never deleted)" || { say "ERROR cannot move $R/nbtrio-$TAGS.jsonl aside"; finish 2; }; }
TAIL="--tier screen --reps 1 --no-early-stop --regime-all --regime-prefill-min $PMIN --regime-retries 2 --regime-pause 10"
if [ "${PREREAD:-0}" = 1 ]; then
  BARG=""; [ "$LEANBLK" != 0 ] && BARG="--block $LEANBLK"
  TAIL=$("$PY" "$PFH/pf_lean.py" args --pmin "$PMIN" $BARG --retries "${LEAN_RETRIES:-2}") || { say "ERROR lean args"; finish 2; }
fi
CMD="$PY tools/pancake/abtest.py bench/specs/nbtrio-$TAGS.json $TAIL --out $R/nbtrio-$TAGS.jsonl"
"$PY" "$PFH/pf_harness_args.py" --abtest "$TREE/tools/pancake/abtest.py" -- bench/specs/nbtrio-$TAGS.json $TAIL --out "$R/nbtrio-$TAGS.jsonl" > /dev/null 2>&1 || [ ! -f "$PFH/pf_harness_args.py" ] || { say "ERROR the harness rejects: $TAIL"; finish 2; }
if [ $CHECK = 1 ]; then say "check ok $TAGS: $CMD"; echo "NBTRIO_CHECK ok"; exit 0; fi
[ $TAGS = iq3s ] && export CAP=58G
if [ "${PREREAD:-0}" = 1 ]; then export ABTEST_PREREAD=1; sh "$PFH/pf_preread.sh" $("$PY" "$PFH/pf_lean.py" packs "$SPEC") 2>&1 | tail -3 | tee -a "$NR/nbtrio.log"; fi
MARK=$NR/$STAGE.start; : > "$MARK"
rtp_start "$NR/$STAGE.rtp"
sha1sum "$POS" "$DEVX" "$STOCK" > "$R/nbtrio-$TAGS.exe.sha1" 2>&1
timeout -k 60 "$CAPS" $CMD > "$R/nbtrio-$TAGS.stdout" 2>&1; rc=$?
rtp_stop
echo $rc > "$R/nbtrio-$TAGS.rc.run"; say "abtest rc=$rc (124 = the cap of $CAPS s cut the run)"
sha1sum "$POS" "$DEVX" "$STOCK" >> "$R/nbtrio-$TAGS.exe.sha1" 2>&1
[ "$(cut -d' ' -f1 "$R/nbtrio-$TAGS.exe.sha1" | sort | uniq -c | awk '$1!=2' | wc -l | tr -d ' ')" = 0 ] || say "WARN a binary changed during the run"
grep -a -i -E "verdict|PROMOTE|MUDDY|DRIFT|PROOF PROBLEM|INERT" "$R/nbtrio-$TAGS.stdout" | tail -12 | tee -a "$NR/nbtrio.log"
"$PY" -I "$N/nb_trio_sum.py" "$R/nbtrio-$TAGS.jsonl" > "$R/nbtrio-$TAGS.summary.txt" 2>&1; cat "$R/nbtrio-$TAGS.summary.txt" | tee -a "$NR/nbtrio.log"
if [ "${PREREAD:-0}" = 1 ]; then
  PM=screen1; [ "$LEANBLK" != 0 ] && PM=block
  "$PY" -I "$PFH/pf_verdict.py" "$R/nbtrio-$TAGS.jsonl" --pack "iq-$TAGS" --file "$R/noise-floor.json" --mode $PM --base stock --out "$R/nbtrio-$TAGS.pfverdict.txt" 2>&1 | tee -a "$NR/nbtrio.log"
fi
"$PY" -I "$N/rd_proof.py" --results "$R" --since "$MARK" --expect "$POS" --expect "$DEVX" --expect "$STOCK" --require-all --build-root "$D" --runtime-version 100500 --out "$NR/$STAGE.proof.txt"; prc=$?
tail -1 "$NR/$STAGE.proof.txt" | tee -a "$NR/nbtrio.log"
rtp_verdict "$NR/$STAGE.rtp" | tee -a "$NR/$STAGE.proof.txt" "$NR/nbtrio.log"
rtpv=$(tail -1 "$NR/$STAGE.proof.txt"); case "$rtpv" in "RT_PROOF BAD"*) prc=7;; esac
nroot=$(grep -a -c "ROCM_ROOT /opt/rocm/core-10.2" "$R/nbtrio-$TAGS.stdout"); say "ROCM_ROOT proof lines in the stdout: $nroot (expect >= $NARMS_START: one per engine start)"; [ "$nroot" -ge "$NARMS_START" ] || { say "PROOF: fewer than $NARMS_START ROCM_ROOT lines: the arms may not have run on core-10.2 (VOID)"; prc=7; }
[ $prc -eq 0 ] || { say "PROOF not ok: the screen is VOID (see $NR/$STAGE.proof.txt)"; [ $rc -eq 0 ] && rc=7; }
echo "NBTRIO_DONE stack=$TAGS rc=$rc"
finish $rc
