#!/bin/sh
# hl_at_prep.sh (first part of stage hlauto): prepares the inputs of spec 1175 on the box.  NOT RUN (PC session 2026-12-03).  Reads and writes only under $D/tune-at and $D/results.
#   1. refuses (rc 2) when the hlatmake ENGINE target did not build (hlatmake-strata.rc; the tuner target is not needed) or the retuned table is missing
#   2. at_tables.py: the mutated table ($D/tune-at/mut/...) and the empty folder $D/tune-at/none
#   3. removes the three cache folders of the autotune arms ($D/tune-at/cache-notab, cache-ontab, cache-mut): they are scratch this stage owns; the first autotune arm must start with NO cache file
#      (the arm after it, at-notab-cached, reads the file the first one wrote)
# Last line: HLATPREP_DONE rc=N.  rc 0 = the spec can run.
D=/home/dan/clone-of-d/pancake-box/leads-test
R=$D/results; mkdir -p "$R"; OUT=$R/hlauto-prep.txt
say() { echo "$*" | tee -a "$OUT"; }
fail() { say "ERROR hlauto-prep: $2"; echo "$1" > $R/hlauto-prep.rc; say "HLATPREP_DONE rc=$1"; exit "$1"; }
: > "$OUT"
say "hlauto-prep $(date '+%F %T')"
[ "$(cat $R/hlatmake-strata.rc 2>/dev/null)" = 0 ] || fail 2 "hlatmake: the engine target did not build (results/hlatmake-strata.rc is not 0); a failed tuner target does not matter here"
[ -x $D/build-hb-at-102/strata ] || fail 2 "no $D/build-hb-at-102/strata"
n=$(grep -a -c "STRATA_HIPBLASLT_AUTOTUNE" $D/build-hb-at-102/strata); say "binary STRATA_HIPBLASLT_AUTOTUNE matches=$n"; [ "${n:-0}" -ge 1 ] || fail 2 "the binary lacks the autotune switch"
[ -f $D/tune102p/gfx1100-hipblaslt-100500.txt ] || fail 2 "no retuned table $D/tune102p/gfx1100-hipblaslt-100500.txt (stage tune102p)"
[ -f $D/hl/at_tables.py ] || fail 2 "no $D/hl/at_tables.py"
mkdir -p $D/tune-at
python3 $D/hl/at_tables.py $D/tune102p/gfx1100-hipblaslt-100500.txt $D/tune-at >> "$OUT" 2>&1 || fail 2 "at_tables.py failed"
[ -f $D/tune-at/mut/gfx1100-hipblaslt-100500.txt ] || fail 2 "no mutated table written"
[ ! -e $D/tune-at/none/gfx1100-hipblaslt-100500.txt ] || fail 2 "the 'no table' file exists"
for c in cache-notab cache-ontab cache-mut; do rm -rf $D/tune-at/$c; done
say "cache folders cleared; the first autotune arm starts with no cache file"
echo 0 > $R/hlauto-prep.rc; say "HLATPREP_DONE rc=0"; exit 0
