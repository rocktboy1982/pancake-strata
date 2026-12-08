#!/bin/sh
# light read-only look-around: ls / cat / small greps only (no du, no recursive find)
D=/home/dan/clone-of-d/pancake-box/leads-test; DATA=/home/dan/clone-of-d/Strata-data
echo "== ls DATA"; ls $DATA | head -40; ls $DATA/packs/q2_0 | head -5
echo "== hdd archive"; ls /mnt/hdd1/archive-pancake | head -40
echo "== rc"; cat $D/results/q20r2make.rc $D/results/hlatmake-strata.rc $D/results/hlatmake.rc
echo "== q20 gate dirs"; ls $D/results/q20-gates $D/results/dm-logs 2>&1 | head
echo "== wt refs"; git -C $D/wt for-each-ref --format='%(refname) %(objectname:short)' | grep -E 'dm|q20|hipb' | head
echo "== inodes"; ls -li $DATA/models/*/*00002-of-00002.gguf
echo "== qwen36 in DATA models"; ls $DATA/models | head -30
