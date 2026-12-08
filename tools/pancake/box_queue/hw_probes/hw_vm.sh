#!/bin/sh
# READ-ONLY probe. Writes only $D/results/hw-vm[-HHMMSS].txt (never overwrites). No sudo except the NOPASSWD dmidecode -t memory. No writes into /sys or /proc.
D=${D:-/home/dan/clone-of-d/pancake-box/leads-test}; R=$D/results
[ -d "$R" ] || { echo "no $R"; exit 2; }
OUT=$R/hw-vm.txt; [ ! -e "$OUT" ] || OUT=$R/hw-vm-$(date +%H%M%S).txt
rd(){ for f in "$@"; do printf "%s=" "$f"; cat "$f" 2>&1 | tr "\n" " "; echo; done; }
sec(){ echo; echo "== $*"; }
# lever 2d: memory-state counters that explain 'only N GiB free in 2 MiB blocks', slow starts and kswapd/kcompactd noise. Run twice (before/after a stage) and diff, or pass a label.
main(){
echo "hw_vm $(date '+%F %T')"
sec free-2MiB
awk '{for(i=5;i<=NF;i++){o=i-5; if(o>=9) t+=$i*(2^o)*4096}} END{printf "free memory in blocks >= 2 MiB (all zones): %.2f GiB\n",t/2^30}' /proc/buddyinfo
grep -E 'MemTotal|MemFree|MemAvailable|^Cached|AnonHuge|Mlocked|Unevictable|Dirty|Writeback:' /proc/meminfo
sec vmstat-counters; grep -E '^(compact_stall|compact_fail|compact_success|compact_daemon_wake|compact_migrate_scanned|thp_fault_alloc|thp_fault_fallback|thp_fault_fallback_charge|thp_collapse_alloc|thp_split_page|pgscan_kswapd|pgscan_direct|pgsteal_kswapd|pgsteal_direct|allocstall_normal|pgmajfault|oom_kill|pswpin|pswpout|workingset_refault_file|numa_hit|pgmigrate_success) ' /proc/vmstat
sec pressure-PSI; for f in memory io cpu; do echo "$f: $(cat /proc/pressure/$f 2>&1 | tr '\n' ' ')"; done
sec reclaim-threads-cpu-time; ps -eo pid,comm,time,pcpu | grep -E 'kswapd|kcompactd|khugepaged|kworker/u' | head -8
sec sysctls; for f in compaction_proactiveness compact_unevictable_allowed min_free_kbytes watermark_scale_factor swappiness; do rd /proc/sys/vm/$f; done; cat /etc/sysctl.d/90-pancake.conf 2>&1
sec swap; swapon --show 2>&1; free -m
sec page-cache-of-pack-optional; if [ -n "${PACKFILE:-}" ] && command -v fincore >/dev/null; then fincore "$PACKFILE"; else echo "set PACKFILE=<path> to see residency (fincore)"; fi
echo "READ: thp_fault_fallback growing between runs = arena lost 2 MiB pages; allocstall/pgscan_direct growing during decode = direct reclaim stalls; compact_stall growing = synchronous compaction (defrag=madvise path)."
}

main "$@" > "$OUT" 2>&1; cat "$OUT"; echo "HW_DONE probe=vm out=$OUT"
