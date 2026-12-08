#!/bin/sh
# pr2_screen.sh   (stage nbposinkscreen)   ONE SCREEN of the Inkling positives on build-pos27: PLAIN DECODE at 32K.   PC-written 2026-12-05, NOT RUN on the box, NOT queued.
# Engine bench mode, one fresh process per run (the way ink_fast_screen.sh / s1_ink.sh measure):  ink-pos27.bin --bench --native <pack> --max-context 131072 --vram-experts-gb 9.81 --draft off --prompt-len 32768 --gen 256
# (no drafter: this is PLAIN one-token decode, the path GQA_SHARED / DEC_SPLITS / DEC_FUSE act on).  Every run removes every STRATA_INK_* switch from the environment first, then sets the arm's own.
# ARMS   base = nothing set (the DEFAULT of the shipped switches);   fuse31 = STRATA_INK_DEC_FUSE=31 (the exact member);   prof = EXACTLY the env of `--profile pancake-inkling-longctx` (INK_ENV of
#        terminal/strata_control/pancake_profile.py at the head, read as text: expected GQA_SHARED=1 DEC_SPLITS=16 DEC_FUSE=31).
# ORDER   base1 fuse31-1 prof-1 | base2 fuse31-2 prof-2 | base3 (the CONTROL REPEAT, late)  = 7 runs, n=2 per arm + the control.  Resumable: finished rows (rc 0) in the csv are not repeated.
# CRITERIA (owner order 2026-12-05):  base-mean = mean of base1, base2.   control drift = |base3 - base-mean| / base-mean.   MUDDY when control drift > 5%: no verdict.
#        fuse31 (the default exact member): PASS when its mean is within +-5% of base-mean.   prof: PASS when its mean is >= +3% over base-mean (else FAIL = below the bar; the number is printed either way).
#        A run whose proof lines are missing (fuse31: 'STRATA_INK_DEC_FUSE=31: exact decode fusions on'; prof: that + the GQA line + the DEC_SPLITS=16 line, and the 'off' line ABSENT) is INERT: the arm is not judged.
# PRIOR DATA (MEASURED on the OLD binary ink-all.bin, stage inkcmbhttp 2026-12-04, DFlash 2 drafter ON, HTTP, median of 3, not plain decode): gqa-dec16-f31 vs stock decode +3.1% at 32768, +12.5% at 65536,
#        +14.1% at 118000, edit / 4096 -1.0% / -2.7%.  PLAIN decode at 32K without the drafter was NEVER measured with these switches: the +8% bar for prof at 32K is the owner's figure and is ABOVE the +3.1% that
#        the drafted bench gave at 32K: a FAIL here is not a surprise, it would only say the 32K gain without the drafter is below +8% (UNVERIFIED either way).
# TIME: hard budget PR2_BUDGET_S (default 2700 s = 45 min, checked before every run; a run that would start after the budget is skipped and the report says TRUNCATED).  ESTIMATE (UNMEASURED): one run =
#        engine load + 32K prefill (1391 tok/s measured on the old binary at 32K, about 24 s) + 256 decode tokens at about 66 tok/s (about 4 s) + 1-2 min start = 2-3 min: 7 runs = 15-20 min.
# Output: results/pr2/screen.csv (arm,rep,rc,decode_tps,prefill_ppts,kv,proof,raw), results/pr2/screen-report.txt, logs results/pr2/screen/.  rc 0 = all 7 runs ok, not INERT, not MUDDY, both verdicts PASS;  1 = a run failed /
#        INERT / MUDDY / a FAIL / TRUNCATED;  2 = guard.   Last line NBPOSINKSCREEN_DONE rc=N   (rc file results/nbposinkscreen.rc)
set -u

. "${PR2_P:-${NB_D:-/home/dan/clone-of-d/pancake-box/leads-test}/nb102}/pr2_common.sh"
STAGE=nbposinkscreen; RCNAME=$STAGE
LEN=${PR2_SCREEN_LEN:-32768}; GEN=${PR2_SCREEN_GEN:-256}; BUDGET=${PR2_BUDGET_S:-2700}
SD=$PR2R/screen; CSV=$PR2R/screen.csv; REP=$PR2R/screen-report.txt
rep() { echo "$*" | tee -a "$REP"; }
pr2_guard || finish 2
busy && { say "ERROR box busy (engine / test / tuner running): not starting"; finish 3; }
mkdir -p "$SD"
PROFENV=$(pr2_profile_env) || PROFENV=""
[ -n "$PROFENV" ] || { say "ERROR no INK_ENV in $WT/terminal/strata_control/pancake_profile.py"; finish 2; }
[ -s "$CSV" ] || echo "arm,rep,rc,decode_tps,prefill_ppts,kv,proof,raw" > "$CSV"
: > "$REP"
{ date; sha256sum "$POSBIN"; rocm-smi --showproductname --showmeminfo vram 2>&1 | grep -E "Card Series|Total Memory|Used Memory" | head -4; uname -r; readlink -f "$MODEL"; cat /sys/bus/pci/devices/*/current_link_speed 2>/dev/null | sort | uniq -c; echo "profile env [$PROFENV] len $LEN gen $GEN budget ${BUDGET}s"; } > "$SD/header.txt" 2>&1
[ "$PROFENV" = "STRATA_INK_DEC_FUSE=31 STRATA_INK_DEC_SPLITS=16 STRATA_INK_GQA_SHARED=1" ] || rep "PROFILE-ENV-DRIFT: expected exactly STRATA_INK_DEC_FUSE=31 STRATA_INK_DEC_SPLITS=16 STRATA_INK_GQA_SHARED=1 (the arm runs the env that was read)"
P_GQA="STRATA_INK_GQA_SHARED=1: global-visit attention"; GQA_OFF="STRATA_INK_GQA_SHARED=1 is taken on the generic gfx1100..gfx1103 path with 24 q / 8 kv heads of 128 only: off"
arm_cfg() { # sets AENV AGREPL AABSENT
  AGREPL=""; AABSENT=""
  case "$1" in
    base) AENV="";;
    fuse31) AENV="STRATA_INK_DEC_FUSE=31"; AGREPL="STRATA_INK_DEC_FUSE=31: exact decode fusions on (";;
    prof) AENV=$PROFENV; AGREPL="$P_GQA|STRATA_INK_DEC_SPLITS=16: decode attention|STRATA_INK_DEC_FUSE=31: exact decode fusions on ("; AABSENT=$GQA_OFF;;
    *) return 1;;
  esac
}
T0=$(date +%s); fails=0; trunc=0
for rr in "base 1" "fuse31 1" "prof 1" "base 2" "fuse31 2" "prof 2" "base 3"; do
  set -- $rr; arm=$1; r=$2
  grep -q "^$arm,$r,0," "$CSV" && continue
  if [ $(( $(date +%s) - T0 )) -ge "$BUDGET" ]; then rep "TRUNCATED: budget ${BUDGET}s reached before run $arm-$r"; trunc=1; continue; fi
  arm_cfg "$arm"
  log=$SD/$arm-$r.log
  say "RUN $arm-$r (env [$AENV])"
  envrun "$AENV" timeout -k 60 1500 "$POSBIN" --bench --native "$MODEL" --max-context 131072 --vram-experts-gb "$VRAM_EXPERTS_GIB" --draft off --prompt-len "$LEN" --gen "$GEN" > "$log" 2>&1
  rc=$?
  line=$(grep '^\[bench\]' "$log" | tail -1)
  dt=$(echo "$line" | sed -n 's/.*decode=\([0-9.]*\) tps agg (.*/\1/p'); pp=$(echo "$line" | sed -n 's/.*prefill=\([0-9.]*\) ppts (\([0-9.]*\)s).*/\1/p')
  kv=$(grep -a -h -o '\[kv\] hip: K/V cache [a-z0-9]*' "$log" | head -1 | sed 's/.*cache //')
  miss=""; [ -z "$AGREPL" ] || miss=$(proofs_missing "$AGREPL" "$log")
  pres=""; [ -z "$AABSENT" ] || pres=$(present_any "$AABSENT" "$log")
  proof=ok; [ -z "$miss" ] && [ -z "$pres" ] || proof=INERT
  if [ $rc -ne 0 ] || [ -z "$dt" ]; then fails=$((fails + 1)); say "FAILED run rc=$rc: $(tail -3 "$log" | tr '\n' ' ' | cut -c1-300)"; echo "$arm,$r,$([ $rc -eq 0 ] && echo 9 || echo $rc),,,${kv:-},failed,-" >> "$CSV"; continue; fi
  echo "$arm,$r,0,$dt,$pp,${kv:-},$proof,ok" >> "$CSV"
  say "  $line  kv=${kv:-?} proof=$proof${miss:+ missing=$miss}${pres:+ present=$pres}"
  [ "$proof" = ok ] || fails=$((fails + 1))
  sleep 5
done
# ---- report
mean() { awk -F, -v a="$1" 'NR > 1 && $1 == a && $2 <= 2 && $3 == 0 && $7 == "ok" && $4 != "" { s += $4; n++ } END { if (n) printf "%.3f %d", s / n, n; else print "0 0" }' "$CSV"; }
one() { awk -F, -v a="$1" -v r="$2" 'NR > 1 && $1 == a && $2 == r && $3 == 0 && $7 == "ok" && $4 != "" { print $4 }' "$CSV" | tail -1; }
set -- $(mean base); BM=$1; BN=$2
set -- $(mean fuse31); FM=$1; FN=$2
set -- $(mean prof); PM=$1; PN=$2
B3=$(one base 3)
rep "== pr2 screen  plain decode $LEN, --draft off, gen $GEN, ink-pos27.bin $(sha256sum "$POSBIN" | cut -c1-16)  ($(date '+%F %T'))"
rep "decode tok/s (mean of ok runs):  base $BM (n=$BN)   fuse31 $FM (n=$FN)   prof $PM (n=$PN)   base-control-repeat ${B3:-none}"
rc=0
if [ "$BN" -lt 2 ] || [ "$FN" -lt 2 ] || [ "$PN" -lt 2 ] || [ -z "$B3" ]; then rep "INCOMPLETE: need n=2 per arm and the control repeat (runs failed / INERT / truncated)"; rc=1; fi
if [ "$BN" -ge 1 ] && [ -n "$B3" ]; then
  DRIFT=$(awk -v b="$BM" -v c="$B3" 'BEGIN { d = (c - b) / b * 100; if (d < 0) d = -d; printf "%.1f", d }')
  rep "CONTROL DRIFT |base-repeat - base-mean| = ${DRIFT}%  (MUDDY above 5%)"
  if awk -v d="$DRIFT" 'BEGIN { exit !(d > 5) }'; then rep "VERDICT MUDDY: the control drifted more than 5%: no verdict on fuse31 or prof"; rc=1
  elif [ "$rc" = 0 ]; then
    DF=$(awk -v b="$BM" -v x="$FM" 'BEGIN { printf "%+.1f", (x - b) / b * 100 }'); DP=$(awk -v b="$BM" -v x="$PM" 'BEGIN { printf "%+.1f", (x - b) / b * 100 }')
    if awk -v d="$DF" 'BEGIN { if (d < 0) d = -d; exit !(d <= 5) }'; then rep "VERDICT fuse31 PASS: ${DF}% vs base (criterion: within +-5%)"; else rep "VERDICT fuse31 FAIL: ${DF}% vs base (criterion: within +-5%)"; rc=1; fi
    if awk -v d="$DP" 'BEGIN { exit !(d >= 3) }'; then rep "VERDICT prof PASS: ${DP}% vs base (criterion: >= +3%)"; else rep "VERDICT prof FAIL: ${DP}% vs base (criterion: >= +3%; prior drafted bench at 32K was +3.1%)"; rc=1; fi
  fi
fi
[ $trunc = 0 ] || rc=1
[ $fails -eq 0 ] || rc=1
rep "(plain-decode figures above are MEASURED only if this stage ran; the prior numbers in the header of the script are from the old binary with the drafter on)"
echo "NBPOSINKSCREEN_DONE rc=$rc"; finish $rc
