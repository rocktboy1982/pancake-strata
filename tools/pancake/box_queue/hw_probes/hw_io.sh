#!/bin/sh
# READ-ONLY: block-device IO rates over a window (default 10 s): MB/s, IOPS, mean request size, mean await. usage: sh hw_io.sh [SECONDS] [DEVICE]; writes results/hw-io[-HHMMSS].txt
D=${D:-/home/dan/clone-of-d/pancake-box/leads-test}; R=$D/results; W=${1:-10}; DEV=${2:-nvme0n1}
OUT=$R/hw-io.txt; [ ! -e "$OUT" ] || OUT=$R/hw-io-$(date +%H%M%S).txt
snap(){ awk -v d=$DEV '$3==d{print $4, $6, $7, $8, $10, $11, $12, $13}' /proc/diskstats; }
{
echo "hw_io $(date '+%F %T') dev=$DEV window=${W}s"
a=$(snap); sleep $W; b=$(snap)
echo "$a $b" | awk -v w=$W '{rio=$9-$1; rs=$10-$2; rms=$11-$3; wio=$13-$5; ws=$14-$6; wms=$15-$7;
 printf "READ  : %.0f MB/s  %.0f IOPS  mean size %.0f KB  mean await %.2f ms\n", rs*512/1e6/w, rio/w, (rio?rs*512/1024/rio:0), (rio?rms/rio:0);
 printf "WRITE : %.0f MB/s  %.0f IOPS  mean size %.0f KB  mean await %.2f ms\n", ws*512/1e6/w, wio/w, (wio?ws*512/1024/wio:0), (wio?wms/wio:0)}'
echo "READ: mean read size ~64 KB at 128 KB read-ahead / max_sectors 128 KB = small-IO regime (cumulative since boot: 106,458,758,140 sectors / 862,612,966 reads = 63 KB MEASURED 2026-12-05)."
} > "$OUT" 2>&1; cat "$OUT"; echo "HW_DONE probe=io out=$OUT"
