#!/bin/sh
# READ-ONLY probe. Writes only $D/results/hw-mem[-HHMMSS].txt (never overwrites). No sudo except the NOPASSWD dmidecode -t memory. No writes into /sys or /proc.
D=${D:-/home/dan/clone-of-d/pancake-box/leads-test}; R=$D/results
[ -d "$R" ] || { echo "no $R"; exit 2; }
OUT=$R/hw-mem.txt; [ ! -e "$OUT" ] || OUT=$R/hw-mem-$(date +%H%M%S).txt
rd(){ for f in "$@"; do printf "%s=" "$f"; cat "$f" 2>&1 | tr "\n" " "; echo; done; }
sec(){ echo; echo "== $*"; }
# lever 1 RAM: DIMM population, rank, speed, voltage; free-block fragmentation; bandwidth tools; prior bandwidth results
main(){
echo "hw_mem $(date '+%F %T')"
sec dmidecode-memory
if sudo -n /usr/sbin/dmidecode -t memory 2>/dev/null | grep -E '^[[:space:]]*(Size|Locator|Bank Locator|Rank|Speed|Configured Memory Speed|Configured Voltage|Part Number|Manufacturer|Type Detail):' | grep -v -E 'No Module|Not Specified'; then :; else echo "NEEDS_SUDO (NOPASSWD dmidecode grant missing); see results/s1mem.dmidecode.txt"; fi
sec populated-vs-AMD-spec
echo "populated slots with Size: see above; 4 x dual-rank at 3200 = AMD 4x2R limit is DDR4-2667 per THIRD-PARTY (5800X3D spec via tomshardware ranking); UNVERIFIED for the 5950X page"
sec meminfo; grep -E 'MemTotal|MemFree|MemAvailable|^Cached|Dirty|Writeback|AnonHuge|Hugepagesize|HugePages_|Mlocked|Unevictable|SwapUsed|SwapTotal|SwapFree' /proc/meminfo
sec buddyinfo-free-GiB-by-order-ge-9
awk '{z=$4" "$2; s=0; for(i=5+9;i<=NF;i++){o=i-5; s+=$i*(2^o)*4096} t[z]+=s} END{for(k in t) printf "zone %s: free in blocks >=2MiB = %.2f GiB\n",k,t[k]/2^30}' /proc/buddyinfo
sec buddyinfo-raw; cat /proc/buddyinfo
sec pagetypeinfo-if-readable; head -40 /proc/pagetypeinfo 2>&1 | cut -c1-160
sec vm-sysctls; for f in compaction_proactiveness compact_unevictable_allowed min_free_kbytes watermark_scale_factor watermark_boost_factor swappiness vfs_cache_pressure dirty_ratio dirty_background_ratio dirty_bytes nr_hugepages overcommit_memory zone_reclaim_mode page-cluster; do rd /proc/sys/vm/$f; done
sec thp; rd /sys/kernel/mm/transparent_hugepage/enabled /sys/kernel/mm/transparent_hugepage/defrag /sys/kernel/mm/transparent_hugepage/khugepaged/defrag /sys/kernel/mm/transparent_hugepage/shmem_enabled
sec edac; ls /sys/devices/system/edac/mc 2>&1 | head -3
sec tools-available; for t in sysbench stress-ng numactl lstopo cpupower perf fio hwloc-ls decode-dimms turbostat; do printf "%s: " $t; command -v $t || echo none; done
sec numactl; numactl -H 2>&1 | head -8
sec prior-bandwidth-kit-T-1986; for f in $R/bwkit-an/analysis.txt $R/bwkit/analysis.txt; do [ -f "$f" ] && { echo "--- $f"; head -60 "$f"; }; done
echo "NOTE FCLK/UCLK/timings are NOT readable from user space here (no ryzen_smu). BIOS screen only."
}

main "$@" > "$OUT" 2>&1; cat "$OUT"; echo "HW_DONE probe=mem out=$OUT"
