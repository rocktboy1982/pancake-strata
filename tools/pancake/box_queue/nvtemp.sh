#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
for h in /sys/class/hwmon/hwmon*; do n=$(cat $h/name 2>/dev/null); case "$n" in nvme*) echo "$h $n"; for t in $h/temp*_input; do l=$(cat ${t%_input}_label 2>/dev/null); echo "  $(basename $t) $l $(cat $t)"; done; for t in $h/temp*_max $h/temp*_crit; do [ -f $t ] && echo "  $(basename $t) $(cat $t)"; done;; esac; done
ls /sys/class/nvme/ 2>/dev/null
cat /sys/class/nvme/nvme0/model 2>/dev/null
