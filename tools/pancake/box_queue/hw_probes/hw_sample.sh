#!/bin/sh
# READ-ONLY probe. Writes only $D/results/hw-sample[-HHMMSS].txt (never overwrites). No sudo except the NOPASSWD dmidecode -t memory. No writes into /sys or /proc.
D=${D:-/home/dan/clone-of-d/pancake-box/leads-test}; R=$D/results
[ -d "$R" ] || { echo "no $R"; exit 2; }
OUT=$R/hw-sample-${1:-x}.txt; [ ! -e "$OUT" ] || OUT=$R/hw-sample-${1:-x}-$(date +%H%M%S).txt
rd(){ for f in "$@"; do printf "%s=" "$f"; cat "$f" 2>&1 | tr "\n" " "; echo; done; }
sec(){ echo; echo "== $*"; }
# STATE-FINGERPRINT SAMPLER (top lever 1): run in the background during any stage; 1 line/s; usage: sh hw_sample.sh LABEL [SECONDS]  (default 120)
# main is called with args, so the header's generic block is bypassed for LABEL
main(){
L=${1:-x}; DUR=${2:-120}
C=/sys/class/drm/card1/device; H=$(ls -d $C/hwmon/hwmon* | head -1)
echo "# hw_sample label=$L start=$(date '+%F %T') dur=${DUR}s; cols: t gpu_busy gpu_sclk_MHz gpu_W gpu_edge gpu_jct gpu_mem cpu_mean_MHz cpu_min cpu_max load1 psi_mem_some10 psi_io_some10 memfree_MiB free2M_GiB compact_stall thp_fallback pgscan_direct idle_s2_entries nvme_temp_mC engine_AnonHuge_MiB(every 10 s)"
i=0; ah=-1
while [ $i -lt $DUR ]; do
 f1=$(cat $H/freq1_input); sc=$((f1/1000000))
 cpu=$(awk '/^cpu MHz/{s+=$4;n++; if(min==""||$4<min)min=$4; if($4>max)max=$4} END{printf "%.0f %.0f %.0f",s/n,min,max}' /proc/cpuinfo)
 psm=$(sed -n 's/^some avg10=\([0-9.]*\).*/\1/p' /proc/pressure/memory); psi=$(sed -n 's/^some avg10=\([0-9.]*\).*/\1/p' /proc/pressure/io)
 mf=$(awk '/MemFree/{print int($2/1024)}' /proc/meminfo)
 f2=$(awk '{for(k=5;k<=NF;k++){o=k-5; if(o>=9) t+=$k*(2^o)*4096}} END{printf "%.1f",t/2^30}' /proc/buddyinfo)
 vm=$(awk '/^compact_stall /{a=$2} /^thp_fault_fallback /{b=$2} /^pgscan_direct /{c=$2} END{print a" "b" "c}' /proc/vmstat)
 s2=0; for c in /sys/devices/system/cpu/cpu[0-9]*; do [ -r $c/cpuidle/state2/usage ] && s2=$((s2+$(cat $c/cpuidle/state2/usage))); done
if [ $((i % 10)) -eq 0 ]; then set -- $(ps -eo pid=,rss= --sort=-rss | head -1); ah=-1; if [ "${2:-0}" -gt 4000000 ]; then ah=$(awk '/AnonHugePages/{print int($2/1024)}' /proc/$1/smaps_rollup 2>/dev/null); fi; fi
 nt=$(cat /sys/class/nvme/nvme0/hwmon*/temp1_input 2>/dev/null | head -1)
 echo "$i $(cat $C/gpu_busy_percent) $sc $(( $(cat $H/power1_average)/1000000 )) $(( $(cat $H/temp1_input)/1000 )) $(( $(cat $H/temp2_input)/1000 )) $(( $(cat $H/temp3_input)/1000 )) $cpu $(cut -d' ' -f1 /proc/loadavg) $psm $psi $mf $f2 $vm $s2 $nt $ah"
 i=$((i+1)); sleep 1
done
}

main "$@" > "$OUT" 2>&1; cat "$OUT"; echo "HW_DONE probe=sample out=$OUT"
