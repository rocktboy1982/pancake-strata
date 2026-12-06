#!/bin/sh
for f in scaling_governor scaling_cur_freq scaling_max_freq scaling_min_freq cpuinfo_max_freq energy_performance_preference scaling_driver; do echo "policy0/$f $(cat /sys/devices/system/cpu/cpufreq/policy0/$f 2>&1)"; done
echo "boost $(cat /sys/devices/system/cpu/cpufreq/boost 2>&1)"
echo "amd_pstate $(cat /sys/devices/system/cpu/amd_pstate/status 2>&1)"
for h in /sys/class/hwmon/hwmon*; do n=$(cat $h/name 2>/dev/null); case "$n" in k10temp*) echo "$h $n"; for t in $h/temp*_input; do echo "  $(basename $t) $(cat ${t%_input}_label 2>/dev/null) $(cat $t)"; done;; esac; done
cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq 2>/dev/null | sort -n | awk '{a[NR]=$1} END{print "cur_freq kHz min",a[1],"median",a[int(NR/2)],"max",a[NR]}'
grep -E "model name|cpu MHz" /proc/cpuinfo | head -3
grep -c . /proc/cpuinfo >/dev/null
