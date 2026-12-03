#!/bin/sh
# av_chunk.v1.sh - A-L prefill chunk sweep (stage avchunk).  Prepared on the PC 2026-12-03, NOT RUN.
# Three screens in this order: 1401 IQ3_S (arena base), 1402 IQ2_XS, 1403 Q2_0.  Each: warmup, c32768, c16384, c8192, c32768-gdn, c32768-late
# (arms differ only by STRATA_GFX11_CHUNK = 32 / 16 / 0; the engine log line 'prompt chunk auto: N tokens' is the proof, a refused chunk is INERT).
# Box layout needed (all copied by the coordinator, read nothing else): $D/avlead/specs/140[123]-av-chunk-sweep-*.json (from bench/specs of branch av-leads),
# the conventions files of the real stages: $D/env-p24.sh, $D/mrgwt/bench/results/2026-12-02-arch/screenp.sh (screenp NAME SPEC PMIN).
# Estimate (label ESTIMATE): 6 starts x ~4-5 min = 25-30 min per spec, ~85 min for the stage plus slow-start redos (up to 2 per arm): 85-120 min.
# Results: $D/results/avchunk-{iq3s,iq2xs,q20}.jsonl / .stdout; summary $D/results/avchunk.summary.txt (prefill tok/s per arm and case).
# Overrides (documented, all optional): AV_ENV (the env file, default the real one), AV_SCREENP (the screenp file), AV_ONLY="iq3s iq2xs q20".
AV_ENV=${AV_ENV:-/home/dan/clone-of-d/pancake-box/leads-test/env-p24.sh}
AV_SCREENP_DEFAULT=/home/dan/clone-of-d/pancake-box/leads-test/mrgwt/bench/results/2026-12-02-arch/screenp.sh
. "$AV_ENV" || exit 1                       # sets D, cd $D/p24wt, rocm env, ABTEST_PYTHON, TMPDIR, exports SPEC_EXE
AV_SCREENP=${AV_SCREENP:-$AV_SCREENP_DEFAULT}
AV=$D/avlead
R=$D/results
[ -f "$AV_SCREENP" ] || { echo "missing $AV_SCREENP" > "$R/avchunk.stdout"; exit 2; }
. "$AV_SCREENP" || exit 2
ONLY=${AV_ONLY:-"iq3s iq2xs q20"}
: > "$R/avchunk.summary.txt"
free_gib() { df -BG --output=avail "$D" | tail -1 | tr -dc '0-9'; }
rc_all=0
for t in $ONLY; do
  case $t in
    iq3s)  N=1401-av-chunk-sweep-iq3s;  L=avchunk-iq3s ;;
    iq2xs) N=1402-av-chunk-sweep-iq2xs; L=avchunk-iq2xs ;;
    q20)   N=1403-av-chunk-sweep-q20;   L=avchunk-q20
           Q=/home/dan/clone-of-d/Strata-data/models/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
           # the Q2_0 pack must be on the SSD (not the parked symlink) exactly as the q20flags stage requires
           if [ -L "$Q" ] || [ ! -f "$D/state-q20/ret.ok" ]; then echo "$t: SKIPPED (Q2_0 pack parked or ret.ok missing)" >> "$R/avchunk.summary.txt"; continue; fi ;;
    *) echo "unknown AV_ONLY entry $t" >> "$R/avchunk.summary.txt"; continue ;;
  esac
  [ -f "$AV/specs/$N.json" ] || { echo "$t: SKIPPED (missing $AV/specs/$N.json)" >> "$R/avchunk.summary.txt"; rc_all=2; continue; }
  g=$(free_gib)
  if [ "${g:-0}" -lt 25 ]; then echo "$t: STOPPED (free disk ${g:-?} GiB below the 25 GiB floor)" >> "$R/avchunk.summary.txt"; rc_all=2; break; fi
  cp "$AV/specs/$N.json" "$D/p24wt/bench/specs/$N.json" || { rc_all=2; continue; }
  export CAP=58G
  screenp "$L" "$N" 1000                    # PMIN 1000 only catches a broken box; the 1780 floor is applied when reading
  rc=$?
  [ $rc -eq 0 ] || rc_all=$rc
  echo "$t: screen rc=$rc" >> "$R/avchunk.summary.txt"
  $ABTEST_PYTHON "$AV/av_pf_cols.py" "$R/$L.jsonl" >> "$R/avchunk.summary.txt" 2>&1
done
echo "AVCHUNK_DONE rc=$rc_all" >> "$R/avchunk.summary.txt"
exit $rc_all
