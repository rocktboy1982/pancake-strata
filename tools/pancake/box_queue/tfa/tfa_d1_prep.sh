#!/bin/sh
# tfa_d1_prep.sh (first part of stage tfa-d1): inputs of spec 1453 (T-D on Q2_0).  NOT RUN.  Guards: Q2_0 real, build-hb-at-102 built (results/hlatmake-strata.rc 0), the retuned table present.
# Creates the EMPTY folder $D/tfa-at/none (the 'no table' arm points at a file inside it that does not exist) and MOVES an earlier $D/tfa-at/cache-notab away (never deletes): the first autotune arm must start with no cache.
. "${TFA_COMMON:-$(dirname "$0")/tfa_common.sh}"
ST=tfa-d1-prep
sh "$T/tfa_pre.sh" $ST nvme25 q20real rc0:hlatmake-strata.rc "bin:$D/build-hb-at-102/strata" "file:$D/tune102p/gfx1100-hipblaslt-100500.txt" "file:$D/d24wt/bench/specs/1175-hl-t5-startup-autotune.json" || exit $?
n=$(grep -a -c "STRATA_HIPBLASLT_AUTOTUNE" "$D/build-hb-at-102/strata"); [ "${n:-0}" -ge 1 ] || fail $ST 2 "binary lacks the autotune switch"
mkdir -p "$D/tfa-at/none"
[ ! -e "$D/tfa-at/none/gfx1100-hipblaslt-100500.txt" ] || fail $ST 2 "the 'no table' file exists"
if [ -e "$D/tfa-at/cache-notab" ]; then mv "$D/tfa-at/cache-notab" "$D/tfa-at/cache-notab.old-$(date +%H%M%S)" || fail $ST 2 "cannot move the old cache"; fi
echo 0 > "$R/$ST.rc"; echo "$ST DONE rc=0"; exit 0
