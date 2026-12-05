#!/bin/sh
# READ-ONLY probe. Writes only $D/results/hw-cstate[-HHMMSS].txt (never overwrites). No sudo except the NOPASSWD dmidecode -t memory. No writes into /sys or /proc.
D=${D:-/home/dan/clone-of-d/pancake-box/leads-test}; R=$D/results
[ -d "$R" ] || { echo "no $R"; exit 2; }
OUT=$R/hw-cstate.txt; [ ! -e "$OUT" ] || OUT=$R/hw-cstate-$(date +%H%M%S).txt
rd(){ for f in "$@"; do printf "%s=" "$f"; cat "$f" 2>&1 | tr "\n" " "; echo; done; }
sec(){ echo; echo "== $*"; }
# lever 2c: do idle states get entered during a decode run? Delta of cpuidle usage/time across 10 s (run WHILE an engine stage decodes). Also IRQ deltas for gpu/nvme.
main(){
echo "hw_cstate $(date '+%F %T') window=${1:-10}s"
W=${1:-10}
st(){ for s in 0 1 2 3; do u=0; t=0; for c in /sys/devices/system/cpu/cpu[0-9]*; do [ -r $c/cpuidle/state$s/usage ] || continue; u=$((u+$(cat $c/cpuidle/state$s/usage))); t=$((t+$(cat $c/cpuidle/state$s/time))); done; echo "state$s $u $t"; done; }
st > $R/.hw-cs-a.$$; grep -E 'amdgpu|nvme' /proc/interrupts | awk '{s=0; for(i=2;i<=33;i++)s+=$i; print $NF, s}' > $R/.hw-irq-a.$$
sleep $W
st > $R/.hw-cs-b.$$; grep -E 'amdgpu|nvme' /proc/interrupts | awk '{s=0; for(i=2;i<=33;i++)s+=$i; print $NF, s}' > $R/.hw-irq-b.$$
sec idle-entries-and-residence; join $R/.hw-cs-a.$$ $R/.hw-cs-b.$$ | awk -v w=$W '{printf "%s entries/s=%.0f  residence_share_of_32cpus=%.3f\n",$1,($4-$2)/w,($5-$3)/(w*1e6*32)}'
for s in 0 1 2 3; do [ -r /sys/devices/system/cpu/cpu0/cpuidle/state$s/name ] && echo "state$s=$(cat /sys/devices/system/cpu/cpu0/cpuidle/state$s/name) exit_latency_us=$(cat /sys/devices/system/cpu/cpu0/cpuidle/state$s/latency)"; done
sec irq-per-s-gpu-nvme; join $R/.hw-irq-a.$$ $R/.hw-irq-b.$$ | awk -v w=$W '{printf "%s %.0f/s\n",$1,($3-$2)/w}' | head
rm -f $R/.hw-cs-?.$$ $R/.hw-irq-?.$$
echo "READ: deep-state (state2) residence_share during decode > 0.3 => cores sleep between waits => wake latency lever is live; ~0 => lever moot."
}

main "$@" > "$OUT" 2>&1; cat "$OUT"; echo "HW_DONE probe=cstate out=$OUT"
