#!/bin/sh
# READ-ONLY probe. Writes only $D/results/hw-cpu[-HHMMSS].txt (never overwrites). No sudo except the NOPASSWD dmidecode -t memory. No writes into /sys or /proc.
D=${D:-/home/dan/clone-of-d/pancake-box/leads-test}; R=$D/results
[ -d "$R" ] || { echo "no $R"; exit 2; }
OUT=$R/hw-cpu.txt; [ ! -e "$OUT" ] || OUT=$R/hw-cpu-$(date +%H%M%S).txt
rd(){ for f in "$@"; do printf "%s=" "$f"; cat "$f" 2>&1 | tr "\n" " "; echo; done; }
sec(){ echo; echo "== $*"; }
# lever 2 CPU: driver, EPP, boost, SMT, topology, C-states, per-core MHz now
main(){
echo "hw_cpu $(date '+%F %T')"
sec lscpu; lscpu | grep -E 'Model name|Thread|Core|Socket|MHz|L2|L3|NUMA|Vulnerab' | cut -c1-160
sec cpufreq-cpu0; C=/sys/devices/system/cpu/cpu0/cpufreq; rd $C/scaling_driver $C/scaling_governor $C/energy_performance_preference $C/energy_performance_available_preferences $C/scaling_min_freq $C/scaling_max_freq $C/cpuinfo_max_freq $C/cpuinfo_min_freq $C/scaling_cur_freq $C/amd_pstate_highest_perf $C/amd_pstate_max_freq $C/amd_pstate_lowest_nonlinear_freq $C/amd_pstate_prefcore_ranking $C/boost
sec amd-pstate-global; rd /sys/devices/system/cpu/amd_pstate/status /sys/devices/system/cpu/amd_pstate/prefcore /sys/devices/system/cpu/cpufreq/boost /sys/devices/system/cpu/smt/control /sys/devices/system/cpu/smt/active
sec epp-all-cpus-distinct; cat /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference 2>/dev/null | sort | uniq -c
sec governor-all-cpus-distinct; cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor | sort | uniq -c
sec topology-siblings-and-L3; for c in 0 1 7 8 15 16 17 23 24 31; do printf "cpu%s core=%s siblings=%s L3shared=%s\n" $c $(cat /sys/devices/system/cpu/cpu$c/topology/core_id) $(cat /sys/devices/system/cpu/cpu$c/topology/thread_siblings_list) $(cat /sys/devices/system/cpu/cpu$c/cache/index3/shared_cpu_list); done
sec cpuidle-states-cpu0; for s in /sys/devices/system/cpu/cpu0/cpuidle/state*; do echo "$(basename $s) name=$(cat $s/name) desc=$(cat $s/desc) latency_us=$(cat $s/latency) residency_us=$(cat $s/residency) disable=$(cat $s/disable) usage=$(cat $s/usage) time_us=$(cat $s/time)"; done
sec cpuidle-driver-governor; rd /sys/devices/system/cpu/cpuidle/current_driver /sys/devices/system/cpu/cpuidle/current_governor
sec disabled-idle-states-all-cpus; cat /sys/devices/system/cpu/cpu*/cpuidle/state*/disable | sort | uniq -c
sec per-cpu-cur-MHz-now; grep -E '^(processor|cpu MHz)' /proc/cpuinfo | paste - - | awk '{printf "cpu%s %s | ",$3,$NF} END{print ""}'
awk '/^cpu MHz/{s+=$4;n++; if(min==""||$4<min)min=$4; if($4>max)max=$4} END{printf "MHz now: mean %.0f min %.0f max %.0f over %d cpus\n",s/n,min,max,n}' /proc/cpuinfo
sec load; cat /proc/loadavg
sec throttle-sources-hint; echo "package power/PPT/EDC/TDC not readable without root/ryzen_smu: UNVERIFIED whether all-core load is PPT-limited"
}

main "$@" > "$OUT" 2>&1; cat "$OUT"; echo "HW_DONE probe=cpu out=$OUT"
