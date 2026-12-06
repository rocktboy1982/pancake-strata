# rc_inst2.sh dry|real  TAG   install of the rc2 / rc3 lines (insert-only): rc2 = after rcnr-iq3s, rc3 = after rcnr-orn
D=/home/dan/clone-of-d/pancake-box/leads-test
MODE=${1:-dry}; TAG=${2:-rc2}
S=$D/stages.txt
LAST=$(grep -v '^[[:space:]]*#' $S | grep -v '^[[:space:]]*$' | tail -1 | cut -d'|' -f1)
echo "last real line: $LAST  (total lines $(wc -l < $S))"
case $TAG in rc2) AFTER=rcnr-iq3s; L=$D/rc/rc2_lines.txt;; rc3) AFTER=rcnr-orn; L=$D/rc/rc3_lines.txt;; *) exit 2;; esac
if [ "$MODE" = dry ]; then
  python3 $D/pf/qinstall.py --tag $TAG --lines $L --expect-last "$LAST" --after $AFTER --dry-run; echo "qinstall rc=$?"; exit 0
fi
[ "$MODE" = real ] || exit 2
if ! mkdir $D/hl/stages.lock 2>/dev/null; then echo "LOCK EXISTS: not breaking it"; exit 3; fi
python3 $D/pf/qinstall.py --tag $TAG --lines $L --expect-last "$LAST" --after $AFTER; rc=$?
rmdir $D/hl/stages.lock; echo "qinstall rc=$rc lock released"; exit $rc
