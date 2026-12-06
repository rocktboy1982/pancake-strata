#!/bin/sh
# nb102 PATCH (vs nb/nb_inkbin.sh): KIND is a 10.2 tag (dev27-102 | pos27-102 | up27-102): the engine is copied from build-KIND (the 10.2 build) to $D/bin/ink-KIND.bin (e.g. ink-dev27-102.bin) and the sha record is
#   results/ink_<KIND with _>_bin.sha256 (ink_dev27_102_bin.sha256: the name rd_patch of nb102 maps the old ink_(all|fast|q8t)_bin.sha256 to).  The 10.0 names are refused.  Proof strings unchanged (dev27 only).
# nb_inkbin.sh KIND   (stage nbink-dev27)   PC-written 2026-12-05, NOT RUN on the box.
# Copy the Inkling engine of build-KIND (target strata-inkling) to $D/bin/ink-KIND.bin (temp + rename; a different older copy is kept as ink-KIND.bin.prev-<sha8>) and record its sha256 in
# results/ink_KIND_bin.sha256 (the file the patched Inkling guards read, rd_patch maps ink_(all|fast|q8t)_bin.sha256 to it).  The old bin/ink-all.bin, ink-fast.bin, ink-q8.bin, stock-inkling.bin are never touched.
# Proof strings (rc 5 when absent = the Inkling carriers are not in this build): 'combination: bit-exact against the stock build = ' (ink-all), 'STRATA_INK_FAST_ATTN_SWA' (inkfast), 'STRATA_INK_Q8_TRUNK=1 (LOSSY' (inkq8) - only for dev27.
# rc 0 = usable.  Result: results/nbink-KIND.rc  Last line NBINK_DONE rc=N
set -u
. "${NB_N:-${NB_D:-/home/dan/clone-of-d/pancake-box/leads-test}/nb102}/nb_common.sh"
KIND=${1:-}; case "$KIND" in dev27-102|pos27-102|up27-102) ;; *) echo "usage: nb_inkbin.sh dev27-102|pos27-102|up27-102 (10.2 only)"; exit 2;; esac
KU=$(echo "$KIND" | tr - _)
STAGE=nbink-$KIND; RCNAME=$STAGE
[ "$(cat "$R/nbmake-$KIND.rc" 2>/dev/null)" = 0 ] || { say "ERROR nbmake-$KIND not rc 0"; finish 2; }
B=$D/build-$KIND
SRCB=$(find "$B" -maxdepth 4 -name strata-inkling -type f 2>/dev/null | head -1)
[ -n "$SRCB" ] && [ -x "$SRCB" ] || { say "ERROR no strata-inkling in $B"; finish 2; }
mkdir -p "$D/bin"; DST=$D/bin/ink-$KIND.bin
new=$(sha256sum "$SRCB" | cut -d' ' -f1)
if [ -f "$DST" ] && [ "$(sha256sum "$DST" | cut -d' ' -f1)" != "$new" ]; then cp "$DST" "$DST.prev-$(sha256sum "$DST" | cut -c1-8)"; fi
cp "$SRCB" "$DST.tmp.$$" && chmod +x "$DST.tmp.$$" && mv "$DST.tmp.$$" "$DST" || { say "ERROR copy"; finish 1; }
echo "$new  $DST" > "$R/ink_${KU}_bin.sha256"
say "ink binary $DST sha256 $new (from $SRCB)"
RC=0
if [ "$KIND" = dev27-102 ]; then
  for s in "combination: bit-exact against the stock build = " "STRATA_INK_FAST_ATTN_SWA" "STRATA_INK_Q8_TRUNK=1 (LOSSY"; do
    if grep -q -a -F "$s" "$DST"; then say "proof string present: $s"; else say "MISSING proof string: $s"; RC=5; fi
  done
fi
echo "NBINK_DONE rc=$RC"; finish $RC
