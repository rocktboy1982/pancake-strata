#!/bin/sh
# pr2_inkbin.sh   (stage nbposinkbin)   PC-written 2026-12-05, NOT RUN on the box.
# Copies the Inkling engine (target strata-inkling, found with the same `find` as nb_make.sh / nb_inkbin.sh) of build-pos27 to $D/bin/ink-pos27.bin and, when the stock build exists, of build-up27 to
# $D/bin/ink-up27.bin (the BASE of the parity smoke).  Temp + rename; a different older copy is kept as <name>.prev-<sha8>; sha256 records results/ink_pos27_bin.sha256 / ink_up27_bin.sha256 (the same
# file names and format nb_inkbin.sh writes, so running both gives the same record).  No other file in $D/bin is touched.
# Depends on: stage nbmake-pos27 (results/nbmake-pos27.rc = 0 AND its NB_USABLE line says usable=1); nbmake-up27 is optional (rc 0 -> base = stock v0.2.27; else base = none, the smoke compares the same binary with itself).
# PROOF STRINGS (grep -a -F in the binary):
#   pos27 PRESENT : STRATA_INK_DEC_FUSE  STRATA_INK_GQA_SHARED  STRATA_INK_DEC_SPLITS  (+ informational: STRATA_INK_DEC_SPLITS_MIN_CTX, STRATA_INK_HASH, 'combination: bit-exact against the stock build = ')
#   pos27 ABSENT  : STRATA_INK_GFX11_FAST STRATA_INK_KV_INT8 STRATA_INK_VERIFY_ECAP STRATA_INK_ROUTE_TRACE STRATA_INK_SYNC_H2D  (split out of the positives: absent = the line carries only the verified members)
#   up27 ABSENT   : all eight switch names above (stock v0.2.27 has none of them; git grep of the tree on the PC: 0 files) and PRESENT: STRATA_INK_HASH (stock has the hash probe).
# rc 0 usable.  2 guard / missing input.  1 copy failed.  5 a proof string wrong (the binary is not the line it should be).
# Results: results/nbposinkbin.rc, results/nbposinkbin.base (up27|none), results/pr2/nbposinkbin.txt; log results/nb/nbposinkbin.log.   Last line NBPOSINKBIN_DONE rc=N
set -u
. "${PR2_P:-${NB_D:-/home/dan/clone-of-d/pancake-box/leads-test}/nb102}/pr2_common.sh"
STAGE=nbposinkbin; RCNAME=$STAGE
REP=$PR2R/nbposinkbin.txt; : > "$REP"
rep() { echo "$*" | tee -a "$REP"; }
pr2_tools || finish 2
pr2_build_guard pos27 || finish 2
mkdir -p "$D/bin"
# copy KIND : sets C_SRC C_DST C_SHA
copy_one() {
  SRCB=$(pr2_find_ink "$1")
  [ -n "$SRCB" ] && [ -x "$SRCB" ] || { say "ERROR no strata-inkling in $D/build-$1-102"; return 2; }
  DST=$D/bin/ink-$1-102.bin; new=$(sha256sum "$SRCB" | cut -d' ' -f1)
  if [ -f "$DST" ] && [ "$(sha256sum "$DST" | cut -d' ' -f1)" != "$new" ]; then cp "$DST" "$DST.prev-$(sha256sum "$DST" | cut -c1-8)"; fi
  cp "$SRCB" "$DST.tmp.$$" && chmod +x "$DST.tmp.$$" && mv "$DST.tmp.$$" "$DST" || { say "ERROR copy to $DST"; return 1; }
  echo "$new  $DST" > "$R/ink_$1_102_bin.sha256"
  rep "ink binary $DST sha256 $new size $(wc -c < "$DST" | tr -d ' ') (10.2 build, from $SRCB, build head $(git -C "$D/$1wt" log --oneline -1 2>/dev/null | cut -c1-60))"
  return 0
}
RC=0
copy_one pos27 || finish $?
for s in $INK_PRESENT; do
  if grep -q -a -F -- "$s" "$POSBIN"; then rep "pos27 proof present: $s"; else rep "pos27 MISSING (must be present): $s"; RC=5; fi
done
for s in $INK_ABSENT; do
  if grep -q -a -F -- "$s" "$POSBIN"; then rep "pos27 PRESENT (must be ABSENT, split out of the positives): $s"; RC=5; else rep "pos27 proof absent: $s"; fi
done
for s in STRATA_INK_DEC_SPLITS_MIN_CTX STRATA_INK_HASH "combination: bit-exact against the stock build = " "STRATA_INK_GQA_SHARED=1: global-visit attention"; do
  if grep -q -a -F -- "$s" "$POSBIN"; then rep "pos27 info present: $s"; else rep "pos27 NOTE not found (the smoke needs it): $s"; RC=5; fi
done
BASE=none
if [ "$(cat "$R/nbmake-up27-102.rc" 2>/dev/null)" = 0 ] && grep -q "NB_USABLE tag=up27-102 .*usable=1" "$NR/nbmake-up27-102.log" 2>/dev/null; then
  if copy_one up27; then
    BASE=up27
    for s in $INK_PRESENT $INK_ABSENT STRATA_INK_DEC_SPLITS_MIN_CTX; do
      if grep -q -a -F -- "$s" "$BASEBIN"; then rep "up27 PRESENT (stock must not have it): $s"; BASE=none; fi
    done
    grep -q -a -F -- "STRATA_INK_HASH" "$BASEBIN" || { rep "up27 has no STRATA_INK_HASH probe: no base hash comparison possible"; BASE=none; }
    [ "$BASE" = up27 ] && rep "up27 proofs ok (none of the 9 switch names present, STRATA_INK_HASH present): base = stock v0.2.27 Inkling engine"
  else rep "up27: copy failed (rc $?): base = none"; fi
else
  rep "up27: nbmake-up27-102 not rc 0 / not USABLE: base = none (the smoke then compares the pos27 binary with itself twice; it proves reproducibility, NOT equality with stock)"
fi
echo "$BASE" > "$R/nbposinkbin.base"
rep "base mode for the smoke: $BASE"
echo "NBPOSINKBIN_DONE rc=$RC"; finish $RC
