#!/bin/sh
# d1r_undo.sh [--dry-run|--apply]: put the full nbft-q4-d1 back (after nbft-q4-p2, its old place) and move nbft-q4-d1r to stages.held.txt.  Locked, insert-only for the queue file apart from the one moved line.
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D || exit 2
MODE=${1:---dry-run}
n=0; until mkdir hl/stages.lock 2>/dev/null; do n=$((n+1)); [ $n -gt 30 ] && { echo "LOCK BUSY after 15 min: nothing done"; exit 3; }; sleep 30; done
trap 'rmdir hl/stages.lock' EXIT
if [ "$MODE" = "--dry-run" ]; then python3 hl/d1r/d1r_hold.py --undo --dry-run; exit $?; fi
[ "$MODE" = "--apply" ] || { echo "usage: $0 --dry-run|--apply"; exit 2; }
python3 hl/d1r/d1r_hold.py --undo
