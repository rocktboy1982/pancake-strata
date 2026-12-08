#!/bin/sh
# pfcmp_install.sh [--dry-run|--apply]: ONE locked step: insert nbmemfix-cmpo pf27cmpo nbmemfix-cmpq pf27cmpq after kn27rb2 (qinstall tag pfcmp1, backup stages.txt.bak-pfcmp1)
# and hold the five replaced stages (pfcmp_hold.py, backup stages.txt.bak-pfcmphold).  Edit lock hl/stages.lock: retry every 30 s up to 15 min.  Insert first, hold second, so the queue
# is never without a pf27 comparison; if the hold is refused after the insert the insert is undone (qinstall --undo, same lock).
# UNDO afterwards (re-queue the held lines): sh pfcmp_undo.sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D || exit 2
MODE=${1:---dry-run}
n=0; until mkdir hl/stages.lock 2>/dev/null; do n=$((n+1)); [ $n -gt 30 ] && { echo "LOCK BUSY after 15 min: nothing done"; exit 3; }; sleep 30; done
trap 'rmdir hl/stages.lock' EXIT
LAST=$(grep -v '^#' stages.txt | grep -v '^$' | tail -1 | cut -d'|' -f1)
echo "last real stage: $LAST"
if [ "$MODE" = "--dry-run" ]; then
  python3 pf/qinstall.py --tag pfcmp1 --lines hl/pfcmp_lines.txt --expect-last "$LAST" --after kn27rb2 --dry-run || exit $?
  python3 hl/pfcmp_hold.py --dry-run; exit $?
fi
[ "$MODE" = "--apply" ] || { echo "usage: $0 --dry-run|--apply"; exit 2; }
python3 pf/qinstall.py --tag pfcmp1 --lines hl/pfcmp_lines.txt --expect-last "$LAST" --after kn27rb2 || { echo "INSTALL REFUSED: nothing changed"; exit 4; }
if ! python3 hl/pfcmp_hold.py; then
  echo "HOLD REFUSED after the insert: undoing the insert"; python3 pf/qinstall.py --tag pfcmp1 --undo; exit 5
fi
wc -l < stages.txt
grep -n -E '^(nbmake-kn27-102b|kn27rb2|nbmemfix-cmpo|pf27cmpo|nbmemfix-cmpq|pf27cmpq|nbmake-mq27w-102|pf27c|pf27k|pf27t)' stages.txt | cut -c1-70
