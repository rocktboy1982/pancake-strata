#!/bin/sh
# 2026-12-05 repairs (nothing deleted; every marker/file is renamed or copied with -n):
# 1) q36 base presets exist only in p24wt: copy the missing ones (no overwrite) into pos27wt and dev27wt (kvw-c-q6/orn failed: FileNotFoundError qwen36-ud-q4_k_xl-q36-box.json)
# 2) nbtrio-iq2xs: the first run was killed at 04:13 (busy=1) and left results/nbtrio-iq2xs.jsonl: rename it, rename the .failed marker so the stage reruns
# 3) nbkvw-c-q6 / nbkvw-c-orn: rename the .failed markers
# 4) Q2_0 chain: insert nbmovemfh (owner click: move moved-from-home to the HDD) before nbtlret2 and rename the nbtlret2/nbtl-q20-speed .failed and nbtlpark .done markers
D=/home/dan/clone-of-d/pancake-box/leads-test
for f in $D/p24wt/configs/pancake/*q36*.json $D/p24wt/configs/pancake/*ornith*.json; do
  [ -f "$f" ] || continue; b=$(basename "$f")
  for W in pos27wt dev27wt; do
    [ -d $D/$W/configs/pancake ] || continue
    [ -e $D/$W/configs/pancake/$b ] || { cp -n "$f" $D/$W/configs/pancake/$b && echo "copied $b -> $W"; }
  done
done
[ -e $D/results/nbtrio-iq2xs.jsonl ] && mv $D/results/nbtrio-iq2xs.jsonl $D/results/nbtrio-iq2xs.jsonl.partial-0413 && echo "renamed partial trio jsonl"
for s in nbtrio-iq2xs nbkvw-c-q6 nbkvw-c-orn; do
  [ -e $D/state/$s.failed ] && mv $D/state/$s.failed $D/state/$s.failed.fix-20261205 && echo "renamed marker $s"
done
python3 $D/hl/ins_move.py
grep -n -E '^(nbtrio-iq2xs|nbmovemfh|nbtlret2|nbtl-q20-speed|nbtlpark|nbkvw-c-q6|nbkvw-c-orn)\|' $D/stages.txt | cut -c1-60
