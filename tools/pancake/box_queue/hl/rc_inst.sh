# rc_inst.sh dry|real   install of the rc verification block (tag rc1), insert-only, before nbmake-mq27w-102 (fallback: after pf27cmpq)
D=/home/dan/clone-of-d/pancake-box/leads-test
MODE=${1:-dry}
S=$D/stages.txt
LAST=$(grep -v '^[[:space:]]*#' $S | grep -v '^[[:space:]]*$' | tail -1 | cut -d'|' -f1)
echo "last real line: $LAST  (total lines $(wc -l < $S))"
grep -n "^pf27cmpq|\|^nbmake-mq27w-102|" $S | cut -c1-60
POS=--before; NAME=nbmake-mq27w-102
grep -q "^$NAME|" $S || { POS=--after; NAME=pf27cmpq; echo "FALLBACK $POS $NAME"; }
if [ "$MODE" = dry ]; then
  python3 $D/pf/qinstall.py --tag rc1 --lines $D/hl/rc_lines.txt --expect-last "$LAST" $POS $NAME --dry-run; echo "qinstall rc=$?"; exit 0
fi
[ "$MODE" = real ] || exit 2
if ! mkdir $D/hl/stages.lock 2>/dev/null; then echo "LOCK EXISTS: not breaking it"; exit 3; fi
python3 $D/pf/qinstall.py --tag rc1 --lines $D/hl/rc_lines.txt --expect-last "$LAST" $POS $NAME; rc=$?
rmdir $D/hl/stages.lock; echo "qinstall rc=$rc lock released"; exit $rc
