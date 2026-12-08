#!/bin/sh
# rc_receipt.sh   (stage rcreceipt)   PC-written 2026-12-06, adapted 2026-12-07, NOT RUN until the stage starts.  Writes results/rc-receipt.txt: the verification receipt the PC promotion script reads
# (scp it to the PC; the owner copies it by hand).  It records WHICH tree was verified: HEAD and TREE of $D/rc27wt (must equal $D/nb/rc27.head), the binary sha256 and the verdict line of every verification stage.
# RC_RECEIPT ok only when: nbmake-rc27-102 rc 0; rchost rc 0; every rcnr-PACK (iq2xs iq3s q36 orn) summary has RC_VERDICT ok (MUDDY / REGRESS / NODATA / not-run = NOT-OK: rerun or owner decision).  q20: not run (shard parked).
set -u
. "${NB_N:-${NB_D:-/home/dan/clone-of-d/pancake-box/leads-test}/nb102}/nb_common.sh"
STAGE=rcreceipt; RCNAME=rcreceipt
W=$D/rc27wt; OUT=$R/rc-receipt.txt
[ -d "$W" ] || { say "ERROR no $W"; finish 2; }
OK=1; HD=$(git -C $W rev-parse HEAD); [ "$HD" = "$(cat "$D/nb/rc27.head" 2>/dev/null)" ] || OK=0
{ echo "RC_HEAD=$HD"; echo "RC_TREE=$(git -C $W rev-parse HEAD^{tree})"; echo "DATE=$(date '+%F %T') box clock"
  echo "SHA256_STRATA_102=$(sha256sum $D/build-rc27-102/strata 2>/dev/null | cut -d' ' -f1)"
  for s in nbmake-rc27-102 rchost; do v=$(cat "$R/$s.rc" 2>/dev/null || echo missing); echo "RC_$s=$v"; [ "$v" = 0 ] || OK=0; done
  grep -a "RC_TESTS" "$NR/rchost.log" 2>/dev/null | tail -1
  for p in iq2xs iq3s q36 orn; do f=$R/rcnr-$p.summary.txt
    if [ -f "$f" ]; then v=$(grep -a "^RC_VERDICT" "$f" | tail -1 | awk '{print $2}'); else v=not-run; fi
    pv=$(grep -a "^RD_PROOF" "$NR/rcnr-$p.proof.txt" 2>/dev/null | tail -1 | awk '{print $2}')
    echo "NR_$p=$v proof=${pv:-none} stage_rc=$(cat "$R/rcnr-$p.rc" 2>/dev/null || echo missing)"; [ "$v" = ok ] || OK=0
  done
  echo "NR_q20=not-run (Q2_0 shard parked)"
  echo "RC_RECEIPT=$([ $OK = 1 ] && echo ok || echo NOT-OK)"; } | tee "$OUT"
say "receipt written to $OUT"; [ $OK = 1 ] && finish 0 || finish 1
