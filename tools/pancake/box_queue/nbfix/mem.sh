#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
ls results | grep -i -E 's1mem|s1-mem' | head -4
f=$(ls -t results/s1mem*.stdout results/s1-mem*.stdout results/s1mem*.txt 2>/dev/null | head -1); echo $f
cut -c1-220 $f 2>/dev/null | head -40
sudo -n /usr/sbin/dmidecode -t memory 2>/dev/null | grep -E 'Speed|Configured|Type:|Size:|Manufacturer|Part' | sort | uniq -c | head -12
cat /sys/kernel/mm/transparent_hugepage/enabled; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null
