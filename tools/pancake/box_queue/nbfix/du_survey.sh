#!/bin/sh
# read-only: what is big on the nvme (top level of the repo dir and the data dir)
D=/home/dan/clone-of-d
cd $D && du -m --max-depth=1 . 2>/dev/null | sort -rn | head -12
echo ---
cd $D/pancake-box/leads-test && du -m --max-depth=1 . 2>/dev/null | sort -rn | head -14
echo ---
cd $D/Strata-data && du -m --max-depth=2 . 2>/dev/null | sort -rn | head -14
