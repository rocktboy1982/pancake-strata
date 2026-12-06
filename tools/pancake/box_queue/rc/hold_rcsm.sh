#!/bin/sh
# hold_rcsm.sh [--undo]: take hl/stages.lock (waits up to 5 min, never breaks it), run hold_rcsm.py, release.
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
n=0; until mkdir hl/stages.lock 2>/dev/null; do n=$((n+1)); [ $n -gt 20 ] && { echo "lock busy"; exit 3; }; sleep 15; done
trap 'rmdir hl/stages.lock' EXIT
python3 rc/hold_rcsm.py "$@"
