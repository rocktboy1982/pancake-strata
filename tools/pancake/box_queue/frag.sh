#!/bin/sh
F=/home/dan/clone-of-d/Strata-data/models/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
which filefrag
filefrag $F 2>&1 | tail -2
filefrag -v $F 2>&1 | awk 'NR>3' | head -5
lsblk -o NAME,ROTA,TYPE,SIZE,MODEL /dev/nvme0n1 2>&1 | head -8
cat /sys/block/nvme0n1/queue/nr_requests /sys/block/nvme0n1/device/queue_count 2>&1 | head -2
