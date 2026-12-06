#!/bin/sh
# READ-ONLY: names of the marker files in state/ (done / failed) and the held stages file size
D=/home/dan/clone-of-d/pancake-box/leads-test
ls "$D/state" | grep -E '\.(done|failed)$' | sort
echo "## held"
[ -f "$D/stages.held.txt" ] && cut -d'|' -f1 "$D/stages.held.txt"
