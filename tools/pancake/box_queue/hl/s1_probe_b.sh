#!/bin/sh
# s1_probe_b.sh : READ-ONLY. q36 path string, ROCm 10.2 builds, env files (cat only).
D=${S1_D:-/home/dan/clone-of-d/pancake-box/leads-test}
for b in build-d24 build-d24-102 build-p24-102 build-dm build-mrg build-q20; do
  e=$D/$b/strata
  [ -f "$e" ] || { echo "$b: no executable"; continue; }
  echo "$b q36path=$(grep -a -c -F 'strata-q36' "$e") FA=$(grep -a -c -F STRATA_Q36_FA "$e") SPLITGRID=$(grep -a -c -F STRATA_QSA_SPLIT_GRID "$e") BATCHMEM=$(grep -a -c -F 'go as one hipMemcpyBatchAsync' "$e") $(ls -l --time-style=+%F_%T "$e" | awk '{print $6}')"
done
for f in env-d24.sh env-hl102d.sh env-hl102.sh; do echo "--- $f"; cut -c1-260 "$D/$f" | head -40; done
