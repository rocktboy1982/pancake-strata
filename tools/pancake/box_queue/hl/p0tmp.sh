D=/home/dan/clone-of-d/pancake-box/leads-test
uname -r; cat /proc/version | head -1
lscpu | grep -E "Model name|MHz|Thread|L3|NUMA|Flags" | cut -c1-200
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_driver /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
cat /sys/devices/system/cpu/amd_pstate/status 2>&1
cat /sys/devices/system/cpu/smt/control
cat /sys/kernel/mm/transparent_hugepage/enabled /sys/kernel/mm/transparent_hugepage/defrag
for f in compaction_proactiveness min_free_kbytes watermark_scale_factor swappiness vfs_cache_pressure nr_hugepages overcommit_memory dirty_ratio; do echo $f=$(cat /proc/sys/vm/$f); done
grep -E "MemTotal|MemFree|Hugepages|Huge|Cached" /proc/meminfo
for d in /sys/class/drm/card*/device; do echo $d; cat $d/vendor $d/device $d/current_link_speed $d/current_link_width $d/max_link_speed $d/power_dissipation 2>&1; done 2>&1 | head -30
which sysbench stress-ng tuned cpupower lstopo numactl rocm-smi rocminfo 2>&1
ls $D/results | head -5; ls $D/results | wc -l; ls $D/results | grep -E "^(s1mem|hw)" 
for h in /sys/class/drm/card*/device/hwmon/hwmon*; do echo $h; ls $h | tr '\n' ' '; echo; cat $h/power1_cap $h/power1_cap_max $h/temp1_input 2>&1; done | head -20
cat /sys/class/drm/card*/device/power_dpm_force_performance_level /sys/class/drm/card*/device/pp_power_profile_mode 2>&1 | head -20
