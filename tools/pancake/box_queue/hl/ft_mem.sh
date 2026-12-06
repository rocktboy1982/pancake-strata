#!/bin/sh
# READ-ONLY memory-state snapshot -> $D/hl/ftcp/mem_state.txt
D=/home/dan/clone-of-d/pancake-box/leads-test
O=$D/hl/ftcp/mem_state.txt
{
echo "date $(date '+%F %T')"; uptime
for k in compaction_proactiveness compact_unevictable_allowed min_free_kbytes watermark_scale_factor watermark_boost_factor nr_hugepages nr_overcommit_hugepages swappiness vfs_cache_pressure dirty_ratio extfrag_threshold zone_reclaim_mode; do echo "vm.$k=$(cat /proc/sys/vm/$k 2>/dev/null)"; done
echo "THP: $(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null) defrag: $(cat /sys/kernel/mm/transparent_hugepage/defrag 2>/dev/null)"
grep -E 'MemTotal|MemFree|MemAvailable|^Cached|Mlocked|HugePages|Hugepagesize|AnonHuge|Unevictable' /proc/meminfo
echo "--- buddyinfo"; cat /proc/buddyinfo
echo "--- pagetypeinfo (head)"; head -30 /proc/pagetypeinfo 2>&1
echo "--- compaction vmstat"; grep -E 'compact_|thp_|pgscan_direct|pgsteal_direct|allocstall' /proc/vmstat
echo "--- sysctl.d"; ls -l /etc/sysctl.d/ 2>&1; cat /etc/sysctl.d/90-pancake.conf 2>&1
echo "--- cmdline"; cat /proc/cmdline
echo "--- sudoers (readable only?)"; ls -l /etc/sudoers.d 2>&1
echo "--- ulimit"; ulimit -l
echo "--- memfix.log tail"; tail -40 $D/results/memfix.log 2>&1
echo "--- kcompactd cpu"; ps -eo pid,comm,time | grep -E 'kcompactd|kswapd'
echo "--- oomd"; systemctl is-active systemd-oomd 2>&1
echo "--- free -m"; free -m
} > "$O" 2>&1
