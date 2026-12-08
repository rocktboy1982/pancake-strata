#!/bin/sh
# hl_health.sh (stage hlhealth): T3 table-health verification arms (hl_health3.py), through the abtest start path of p24wt.  NOT RUN (PC session 2026-12-03).  Idle box only.
#   Needs: stage hlallmake done (build-hb-102/strata with the T3 switches), $D/tune102p table, $D/hl/hl_health3.py.  Writes $D/results/hlhealth/{*.json,*.log,hlhealth.txt}, results/hlhealth.rc.
#   Five engine starts, three of them expected to be REFUSED before ready (fast), two to load the model (clean, default): ESTIMATE (NOT measured) 8-12 min (plan: hlhealth ~10 min).
D=/home/dan/clone-of-d/pancake-box/leads-test
R=$D/results; mkdir -p $R/hlhealth; O=$R/hlhealth.txt
fail() { echo "ERROR hlhealth: $2" | tee -a "$O"; echo "$1" > $R/hlhealth.rc; echo "HLHEALTH_DONE rc=$1" | tee -a "$O"; exit "$1"; }
: > "$O"; echo "hlhealth $(date '+%F %T')" | tee -a "$O"
[ "$(cat $R/hlallmake-strata.rc 2>/dev/null)" = 0 ] || fail 2 "target strata of hlallmake did not build (results/hlallmake-strata.rc)"
[ -x $D/build-hb-102/strata ] || fail 2 "no build-hb-102/strata"
[ "$(grep -a -c STRATA_HIPBLASLT_TABLE_MIN_APPLIED $D/build-hb-102/strata)" -ge 1 ] || fail 2 "build-hb-102/strata lacks the T3 switches"
[ -f $D/hl/hl_health3.py ] || fail 2 "no $D/hl/hl_health3.py"; [ -f $D/tune102p/gfx1100-hipblaslt-100500.txt ] || fail 2 "no tune102p table"
if pgrep -f "[n]inja|[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[c]test|[t]une_hipblaslt|[r]ocprof" >/dev/null 2>&1; then fail 3 "the box is busy: not starting"; fi
cd $D/d24wt || fail 2 "no p24wt"
. $D/env-hl102d.sh
python3 $D/hl/hl_health3.py $R/hlhealth 2>&1 | tee -a "$O"; rc=$?
[ -n "$rc" ] || rc=1
grep -q "HLHEALTH_VERDICT ALL PASS" "$R/hlhealth/hlhealth.txt" 2>/dev/null && rc=0 || rc=1
echo $rc > $R/hlhealth.rc; echo "HLHEALTH_DONE rc=$rc" | tee -a "$O"; exit $rc
