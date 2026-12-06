#!/bin/sh
# hl_nk_tune.sh (stage hlnk-tune): T2 table writer on the box.  Runs the tuner of build-hb-102 with --format v3 on ROCm 10.2, MODE full (every row of the 73-row table at its own T,
# plus the same shapes at 8192,16384,32768), then derives the three tables of the hlnk-run arms (nk_tables.py).  NOT RUN (PC session 2026-12-03).  Idle box only.
#   Needs: stage hlallmake done (build-hb-102/tune_hipblaslt with --format), $D/tune102p/gfx1100-hipblaslt-100500.txt (the shape list), $D/hl/nk_tables.py.
#   Output: $D/tune102v3/{raw-v3.txt, gfx1100-hipblaslt-100500.txt (the V3 table), tune.log, nk-v1/, nk-v3/, nk-v3-mut/}; $D/results/hlnk-tune.txt (+ .rc).  Last line HLNK_TUNE_DONE rc=N.
#   Header check: the table must carry hipBLASLt version 100500 and a V3 header; catalog fingerprints are printed ('catalog dtype=.. algos=.. fingerprint=..' lines, kept in tune.log).
# ESTIMATE (NOT measured): the legacy-path tuner took about 205 s for MODE full per the T2 agent's note (tune102p); v3 adds two getAllAlgos calls and the hashes: 4-10 min incl. a warm-up case.
D=/home/dan/clone-of-d/pancake-box/leads-test
R=$D/results; mkdir -p "$R"; O=$R/hlnk-tune.txt; OUT=$D/tune102v3; ROCM=/opt/rocm/core-10.2
BUILD=$D/build-hb-102; TUNE=$BUILD/tune_hipblaslt; SRC_TABLE=$D/tune102p/gfx1100-hipblaslt-100500.txt
fail() { echo "ERROR hlnk-tune: $2" | tee -a "$O"; echo "$1" > $R/hlnk-tune.rc; echo "HLNK_TUNE_DONE rc=$1" | tee -a "$O"; exit "$1"; }
: > "$O"; echo "hlnk-tune $(date '+%F %T')" | tee -a "$O"
[ "$(cat $R/hlallmake-tune.rc 2>/dev/null)" = 0 ] || fail 2 "tuner target of hlallmake did not build (results/hlallmake-tune.rc)"
[ -x $TUNE ] || fail 2 "no $TUNE"; [ -f $SRC_TABLE ] || fail 2 "no $SRC_TABLE"; [ -f $D/hl/nk_tables.py ] || fail 2 "no $D/hl/nk_tables.py"
[ -d $ROCM/lib ] || fail 2 "no $ROCM/lib"
if pgrep -f "[n]inja|[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[c]test|[t]une_hipblaslt|[r]ocprof" >/dev/null 2>&1; then fail 3 "the box is busy: not starting"; fi
mkdir -p $OUT
TOKENS=8192,16384,32768
awk -v toks="$TOKENS" 'BEGIN{n=split(toks,tk,",")}
  NR>2 && NF>=6 && $1!="" { c[$1","$5","$2","$3","$4]=1; if ($5==8192 && $2>1) for(i=1;i<=n;i++) c[$1","tk[i]","$2","$3","$4]=1 }
  END{ for(k in c) print "--case " k }' "$SRC_TABLE" | sort > $OUT/cases.txt
NC=$(wc -l < $OUT/cases.txt); [ "$NC" -gt 0 ] || fail 2 "no cases from $SRC_TABLE"
echo "cases=$NC (MODE full of tune-hipblaslt.v1.sh: every row at its own T + the shapes at $TOKENS)" | tee -a "$O"
export LD_LIBRARY_PATH="$ROCM/lib:$LD_LIBRARY_PATH" HIP_VISIBLE_DEVICES=0
HEAVY=$(grep -m1 "bf16,8192,10240,2560,10240" $OUT/cases.txt | sed 's/--case //')
[ -n "$HEAVY" ] && $TUNE --case "$HEAVY" --tuning-out $OUT/warmup.txt > $OUT/warmup.log 2>&1   # clocks ramp; output discarded
T0=$(date +%s)
# shellcheck disable=SC2046
$TUNE $(tr '\n' ' ' < $OUT/cases.txt) --format v3 --alt-pct 3 --tuning-out $OUT/raw-v3.txt > $OUT/tune.log 2>&1 || fail 1 "tuner failed (tail: $(tail -3 $OUT/tune.log | tr '\n' ' '))"
echo "tuned in $(( $(date +%s) - T0 )) s" | tee -a "$O"
grep '^catalog dtype=' $OUT/tune.log | tee -a "$O"
H=$(grep -m1 '^STRATA_HIPBLASLT_TUNING_V3 ' $OUT/raw-v3.txt)
echo "header: $H" | tee -a "$O"
VER=$(echo "$H" | awk '{print $3}'); [ "$VER" = 100500 ] || fail 1 "header version '$VER', expected 100500 (wrong ROCM / BUILD pair)"
DUP=$(awk '!/^#/ && !/^STRATA_/ && NF>=9 {k=$1" "$2" "$3" "$4" "$5; if (seen[k]++) print k}' $OUT/raw-v3.txt | head -1)
[ -z "$DUP" ] || fail 1 "duplicate key in the V3 table: $DUP"
cp $OUT/raw-v3.txt $OUT/gfx1100-hipblaslt-100500.txt
ROWS=$(grep -vc '^#\|^STRATA_' $OUT/raw-v3.txt); echo "rows=$ROWS ; rows with alternates: $(awk '!/^#/ && !/^STRATA_/ {split($0,a,"#"); n=split(a[1],f," "); if (n>=10) c++} END{print c+0}' $OUT/raw-v3.txt)" | tee -a "$O"
[ "$ROWS" -ge 20 ] || fail 1 "only $ROWS rows"
python3 $D/hl/nk_tables.py $OUT/raw-v3.txt $OUT > $OUT/nk_tables.log 2>&1 || fail 1 "nk_tables.py failed: $(tail -2 $OUT/nk_tables.log | tr -s "[:space:]" " ")"
cat $OUT/nk_tables.log | tee -a "$O"
for a in nk-v1 nk-v3 nk-v3-mut; do [ -f $OUT/$a/gfx1100-hipblaslt-100500.txt ] || fail 1 "nk_tables.py did not write $a"; done
echo 0 > $R/hlnk-tune.rc; echo "HLNK_TUNE_DONE rc=0" | tee -a "$O"; exit 0
