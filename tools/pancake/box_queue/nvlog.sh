#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
i=0
while [ $i -lt 1440 ]; do
  echo "$(date +%T)	$(cat /sys/class/hwmon/hwmon0/temp1_input)" >> $D/results/iowatch/nvme-temp.tsv
  sleep 5; i=$((i+1))
done
