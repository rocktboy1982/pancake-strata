#!/bin/sh
# READ-ONLY listing helper (testv2 backtest): prints names/sizes of engine log files, nothing is written.
D=/home/dan/clone-of-d/pancake-box/leads-test
cd "$D/results" || exit 1
echo "## engine logs newer than 2026-12-05 (name size mtime)"
find . -maxdepth 3 -type f \( -name '*engine*' -o -name '*.slowlog' \) -newermt '2026-12-05 00:00' 2>/dev/null | head -120 | while read f; do ls -l --time-style=+%m-%d_%H:%M "$f" | awk '{print $5, $6, $7}'; done
echo "## dirs under results newer"
find . -maxdepth 1 -type d -newermt '2026-12-06 08:00' 2>/dev/null | head -60
