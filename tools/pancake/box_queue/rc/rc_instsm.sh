#!/bin/sh
# rc_instsm.sh real|undo : queue edit of 2026-12-07 (owner: very small rcsm-* test replaces rcnr-iq2xs2 / rcnr-iq3s2).  ONE lock for all steps; insert-only via qinstall (tags rcsm1, rcsm2), then hold_rcsm.py.
#  rcsm1: rcsm-iq2xs, nbmemfix-rc7, rcsm-iq3s after nbmemfix-rc5 | rcsm2: rcreceipt3 after rcnr-orn | hold: rcnr-iq2xs2 nbmemfix-rc6 rcnr-iq3s2 rcreceipt2
D=/home/dan/clone-of-d/pancake-box/leads-test
MODE=${1:-}; S=$D/stages.txt
if ! mkdir $D/hl/stages.lock 2>/dev/null; then echo "LOCK EXISTS: not breaking it"; exit 3; fi
trap 'rmdir $D/hl/stages.lock; echo lock released' EXIT
if [ "$MODE" = undo ]; then
  python3 $D/rc/hold_rcsm.py --undo || exit $?
  python3 $D/pf/qinstall.py --tag rcsm2 --undo; python3 $D/pf/qinstall.py --tag rcsm1 --undo; exit 0
fi
[ "$MODE" = real ] || exit 2
last() { grep -v '^[[:space:]]*#' $S | grep -v '^[[:space:]]*$' | tail -1 | cut -d'|' -f1; }
python3 $D/pf/qinstall.py --tag rcsm1 --lines $D/rc/rcsm_lines.txt --expect-last "$(last)" --after nbmemfix-rc5 || { echo "rcsm1 failed rc=$?: nothing else done"; exit 4; }
python3 $D/pf/qinstall.py --tag rcsm2 --lines $D/rc/rcsm3_lines.txt --expect-last "$(last)" --after rcnr-orn || { echo "rcsm2 failed rc=$?: rcsm1 stays inserted, old stages NOT held"; exit 5; }
python3 $D/rc/hold_rcsm.py || exit 6
grep -v '^#' $S | cut -d'|' -f1 | sed -n '/^nbmake-rc27b-102$/,/^rcreceipt$/p' | tr '\n' ' '; echo
