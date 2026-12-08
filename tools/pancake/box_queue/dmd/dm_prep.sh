#!/bin/sh
# dm_prep.sh (first part of stage dmdscreen): the inputs of spec 1176 on the box.  NOT RUN (PC session 2026-12-03).  Reads $D/results/dmd, writes only $D/tune-dmd and $D/results.
#   1. refuses (rc 2) when dmdmake's engine target did not build, when the ROCm 10.2 dispatch table of dmdh2h102 is missing, or when its header is not "STRATA_PF_DISPATCH_TABLE_V1 gfx1100 100500"
#      (the engine refuses a table of another arch / hipBLASLt version as a whole: the arm would be INERT)
#   2. the table arm's file: $D/tune-dmd/table/pf-dispatch-gfx1100-100500.txt = results/dmd/pf-dispatch-core-10.2-A.txt (a copy; the stage never writes to results)
#   3. a bf16-free copy is NOT made: the bf16 arm differs by STRATA_PF_DISPATCH_BF16=1 only (the engine ignores bf16 dense rows without it and counts them as bf16_off)
#   4. removes the three cache folders of the auto arms ($D/tune-dmd/cache-auto, cache-auto-bf16): scratch this stage owns; the first auto arm must start with NO file (the arm after it, disp-auto-cached, reads what it wrote)
#   5. the retuned hipBLASLt table of the stack (tune102p) must exist: every arm uses it for the library side
# Last line: DMPREP_DONE rc=N.  rc 0 = the spec can run.
D=/home/dan/clone-of-d/pancake-box/leads-test
R=$D/results; mkdir -p "$R"; OUT=$R/dmdscreen-prep.txt
say() { echo "$*" | tee -a "$OUT"; }
fail() { say "ERROR dmdscreen-prep: $2"; echo "$1" > $R/dmdscreen-prep.rc; say "DMPREP_DONE rc=$1"; exit "$1"; }
: > "$OUT"
say "dmdscreen-prep $(date '+%F %T')"
[ "$(cat $R/dmdmake-strata.rc 2>/dev/null)" = 0 ] || fail 2 "dmdmake: the engine target did not build (results/dmdmake-strata.rc is not 0)"
[ -x $D/build-dm-disp/strata ] || fail 2 "no $D/build-dm-disp/strata"
n=$(grep -a -c "STRATA_PF_DISPATCH_MARGIN_PCT" $D/build-dm-disp/strata); say "binary STRATA_PF_DISPATCH_MARGIN_PCT matches=$n"; [ "${n:-0}" -ge 1 ] || fail 2 "the binary lacks the dispatch switch"
T=$R/dmd/pf-dispatch-core-10.2-A.txt
[ -s "$T" ] || fail 2 "no $T (stage dmdh2h102)"
H=$(grep -a -m1 "^STRATA_PF_DISPATCH_TABLE_V1" "$T")
say "table header: $H"
case "$H" in "STRATA_PF_DISPATCH_TABLE_V1 gfx1100 100500 "*) :;; *) fail 2 "the table header is not 'STRATA_PF_DISPATCH_TABLE_V1 gfx1100 100500 ...': the engine would refuse it as a whole";; esac
ROWS=$(grep -a -c -E "^(f16|bf16) " "$T"); DENSE=$(grep -a -c -E "^(f16|bf16) .* dense " "$T"); say "table rows=$ROWS dense=$DENSE"
[ "${ROWS:-0}" -ge 5 ] || fail 2 "fewer than 5 rows in the table"
[ -f $D/tune102p/gfx1100-hipblaslt-100500.txt ] || fail 2 "no retuned library table $D/tune102p/gfx1100-hipblaslt-100500.txt (stage tune102p)"
[ -x $D/build-dm-disp/strata ] || fail 2 "no engine"
mkdir -p $D/tune-dmd/table
cp "$T" $D/tune-dmd/table/pf-dispatch-gfx1100-100500.txt || fail 2 "cannot copy the table"
for c in cache-auto cache-auto-bf16; do rm -rf $D/tune-dmd/$c; done
say "cache folders cleared; the first auto arms start with no cache file; table copied to $D/tune-dmd/table/pf-dispatch-gfx1100-100500.txt"
echo 0 > $R/dmdscreen-prep.rc; say "DMPREP_DONE rc=0"; exit 0
