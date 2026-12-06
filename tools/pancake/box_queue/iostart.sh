#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
mkdir -p $D/results/iowatch
{ date; echo "== mounts"; grep -E "clone-of-d|mnt/pancake| / " /proc/mounts; findmnt -no FSTYPE,OPTIONS /home/dan/clone-of-d 2>&1; echo "== block"; cat /sys/block/nvme0n1/queue/read_ahead_kb /sys/block/nvme0n1/queue/scheduler; ls -l /home/dan/clone-of-d/Strata-data/models/IQ2_XS/*00001-of-00002.gguf; echo "== big io procs (own)"; ps -eo pid,etimes,rss,comm,args --sort=-rss | head -12 | cut -c1-150; } > $D/results/iowatch/static.txt 2>&1
nohup setsid python3 $D/iowatch.py $D/results/iowatch/watch.tsv 7200 2 > /dev/null 2>&1 &
echo started
