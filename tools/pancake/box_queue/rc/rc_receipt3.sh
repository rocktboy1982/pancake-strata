#!/bin/sh
# rc_receipt3.sh (stage rcreceipt3, from rc_receipt2.sh, 2026-12-07): HEAD = 4cf97b940 and TREE 1d158954; gates nbmake-rc27-102, nbmake-rc27b-102, rchost2; iq2xs / iq3s read the SMALL tests rcsm-iq2xs / rcsm-iq3s (rcnr-iq2xs2 / rcnr-iq3s2 are HELD and never read); q36 / orn read rcnr-q36 / rcnr-orn.  Writes results/rc-receipt3.txt.  NOT RUN until the stage starts.
# (scp it to the PC; the owner copies it by hand).  It records WHICH tree was verified: HEAD and TREE of $D/rc27wt (must equal $D/nb/rc27.head), the binary sha256 and the verdict line of every verification stage.
# RC_RECEIPT ok only when: the three gates have rc 0, HEAD/TREE equal, and the verdict of rcsm-iq2xs, rcsm-iq3s, rcnr-q36, rcnr-orn is RC_VERDICT ok (MUDDY / REGRESS / NODATA / not-run = NOT-OK).  q20: not run.
set -u
. "${NB_N:-${NB_D:-/home/dan/clone-of-d/pancake-box/leads-test}/nb102}/nb_common.sh"
STAGE=rcreceipt3; RCNAME=rcreceipt3
W=$D/rc27wt; OUT=$R/rc-receipt3.txt
[ -d "$W" ] || { say "ERROR no $W"; finish 2; }
OLDN=rchost; OK=1; HD=$(git -C $W rev-parse HEAD); [ "$HD" = "$(cat "$D/nb/rc27.head" 2>/dev/null)" ] && [ "$HD" = 4cf97b9406045146c3474501dde03331fc2f70f4 ] || OK=0; [ "$(git -C $W rev-parse HEAD^{tree})" = 1d158954233d4c0742b187d95fc67e294a5bf585 ] || OK=0
{ echo "RC_HEAD=$HD"; echo "RC_TREE=$(git -C $W rev-parse HEAD^{tree})"; echo "DATE=$(date '+%F %T') box clock"
  echo "SHA256_STRATA_102=$(sha256sum $D/build-rc27-102/strata 2>/dev/null | cut -d' ' -f1)"
  for s in nbmake-rc27-102 nbmake-rc27b-102 rchost2; do v=$(cat "$R/$s.rc" 2>/dev/null || echo missing); echo "RC_$s=$v"; [ "$v" = 0 ] || OK=0; done
  grep -a "RC_TESTS" "$NR/rchost2.log" 2>/dev/null | tail -1; echo "OLD_rchost_168f48919=$(cat "$R/$OLDN.rc" 2>/dev/null) (evidence of the previous head, not a gate)"; grep -a "rdna_rawbuf_parity:\|raw_buffer_test:" "$NR/rchost2.log" 2>/dev/null | tail -2
  for p in iq2xs iq3s q36 orn; do case $p in iq2xs|iq3s) pre=rcsm; q=$p;; *) pre=rcnr; q=$p;; esac   # iq2xs / iq3s: the SMALL tests rcsm-iq2xs / rcsm-iq3s
    f=$R/$pre-$q.summary.txt
    if [ -f "$f" ]; then v=$(grep -a "^RC_VERDICT" "$f" | tail -1 | awk '{print $2}'); else v=not-run; fi
    pv=$(grep -a "^RD_PROOF" "$NR/$pre-$q.proof.txt" 2>/dev/null | tail -1 | awk '{print $2}')
    echo "NR_$p=$v proof=${pv:-none} stage_rc=$(cat "$R/$pre-$q.rc" 2>/dev/null || echo missing)"; [ "$v" = ok ] || OK=0
  done
  echo "NR_q20=not-run (Q2_0 shard parked)"
  echo "RC_RECEIPT=$([ $OK = 1 ] && echo ok || echo NOT-OK)"; } | tee "$OUT"
say "receipt written to $OUT"; [ $OK = 1 ] && finish 0 || finish 1
