#!/bin/sh
# READ-ONLY probe. Writes only $D/results/hw-sw[-HHMMSS].txt (never overwrites). No sudo except the NOPASSWD dmidecode -t memory. No writes into /sys or /proc.
D=${D:-/home/dan/clone-of-d/pancake-box/leads-test}; R=$D/results
[ -d "$R" ] || { echo "no $R"; exit 2; }
OUT=$R/hw-sw.txt; [ ! -e "$OUT" ] || OUT=$R/hw-sw-$(date +%H%M%S).txt
rd(){ for f in "$@"; do printf "%s=" "$f"; cat "$f" 2>&1 | tr "\n" " "; echo; done; }
sec(){ echo; echo "== $*"; }
# lever 6 software: kernel, tuned/irqbalance, IRQ affinity, waiter nice/ionice, limits, sysctl.d, mitigations, clocksource
main(){
echo "hw_sw $(date '+%F %T')"
uname -a; cat /proc/cmdline
sec services; for s in tuned irqbalance power-profiles-daemon thermald cpupower; do printf "%s: " $s; systemctl is-active $s 2>&1; done
sec platform-profile; (powerprofilesctl get 2>&1; cat /sys/firmware/acpi/platform_profile 2>&1) | head -3
sec ulimits; ulimit -l; ulimit -n; cat /etc/security/limits.d/*.conf 2>&1 | grep -v '^#'
sec sysctl-pancake; cat /etc/sysctl.d/90-pancake.conf 2>&1
sec sched-misc; for f in /proc/sys/kernel/numa_balancing /proc/sys/kernel/nmi_watchdog /proc/sys/kernel/sched_autogroup_enabled /proc/sys/kernel/perf_event_paranoid /sys/devices/system/clocksource/clocksource0/current_clocksource /sys/kernel/mm/ksm/run; do rd $f; done
sec mitigations; grep -H . /sys/devices/system/cpu/vulnerabilities/* | sed 's#/sys/devices/system/cpu/vulnerabilities/##' | cut -c1-150
sec irq-affinity-gpu-nvme; for irq in $(grep -E 'amdgpu|nvme' /proc/interrupts | awk -F: '{gsub(/ /,"",$1); print $1}'); do echo "irq$irq $(awk -v i="$irq:" '$1==i{print $NF}' /proc/interrupts) affinity=$(cat /proc/irq/$irq/smp_affinity_list 2>&1) effective=$(cat /proc/irq/$irq/effective_affinity_list 2>&1)"; done | head -40
sec waiter-and-queue-processes; ps -eo pid,ni,cls,pri,comm,args | grep -i -E 'waiter' | grep -v grep | cut -c1-200
sec top-cpu-now; ps -eo pid,ni,pcpu,comm --sort=-pcpu | head -8
sec rocm-env-of-largest-process; PID=$(ps -eo pid=,rss= --sort=-rss | head -1 | awk '{print $1}'); tr '\0' '\n' < /proc/$PID/environ 2>/dev/null | grep -E '^(HSA_|HIP_|GPU_|ROCM|LD_LIBRARY|OMP_|GOMP_)' | cut -c1-200
}

main "$@" > "$OUT" 2>&1; cat "$OUT"; echo "HW_DONE probe=sw out=$OUT"
