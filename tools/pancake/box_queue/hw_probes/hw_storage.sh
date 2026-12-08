#!/bin/sh
# READ-ONLY probe. Writes only $D/results/hw-storage[-HHMMSS].txt (never overwrites). No sudo except the NOPASSWD dmidecode -t memory. No writes into /sys or /proc.
D=${D:-/home/dan/clone-of-d/pancake-box/leads-test}; R=$D/results
[ -d "$R" ] || { echo "no $R"; exit 2; }
OUT=$R/hw-storage.txt; [ ! -e "$OUT" ] || OUT=$R/hw-storage-$(date +%H%M%S).txt
rd(){ for f in "$@"; do printf "%s=" "$f"; cat "$f" 2>&1 | tr "\n" " "; echo; done; }
sec(){ echo; echo "== $*"; }
# lever 5 storage: NVMe queue/scheduler/readahead/APST/link/temps, mounts, HDD filesystem
main(){
echo "hw_storage $(date '+%F %T')"
sec block; for b in /sys/block/*; do n=$(basename $b); case $n in loop*|ram*|dm-*) continue;; esac; echo "$n rotational=$(cat $b/queue/rotational) sched=[$(cat $b/queue/scheduler)] ra_kb=$(cat $b/queue/read_ahead_kb) nr_req=$(cat $b/queue/nr_requests) maxsec_kb=$(cat $b/queue/max_sectors_kb) size_sectors=$(cat $b/size)"; done
sec nvme-apst-and-temps; rd /sys/module/nvme_core/parameters/default_ps_max_latency_us /sys/module/nvme_core/parameters/io_timeout
for h in /sys/class/nvme/nvme*/hwmon*; do echo "$h: $(cat $h/name) $(for t in $h/temp*_label; do b=${t%_label}; printf '%s=%s(%s) max=%s crit=%s ' "$(cat $t)" "$(cat ${b}_input)" "" "$(cat ${b}_max 2>/dev/null)" "$(cat ${b}_crit 2>/dev/null)"; done)"; done
sec mounts; findmnt -o TARGET,SOURCE,FSTYPE,OPTIONS 2>&1 | grep -E '^/ |clone-of-d|mnt|pancake|ntfs|fuse' | cut -c1-200
sec df; df -h / /home/dan/clone-of-d 2>&1
sec diskstats; grep -E ' (nvme[0-9]n[0-9]|sd[a-z]) ' /proc/diskstats
sec prior-copy-and-load-rates; grep -h -E 'startload|STARTLOAD|GiB/s' $R/hddmove.log $R/../../results/hddmove.log 2>/dev/null | tail -5
echo "READ: APST max latency 0 or small + temp near max => bimodal pack load 0.40-0.65 vs 0.9-1.0 GiB/s (T-1667) may be NVMe power-state / thermal; check temp vs _max."
}

main "$@" > "$OUT" 2>&1; cat "$OUT"; echo "HW_DONE probe=storage out=$OUT"
