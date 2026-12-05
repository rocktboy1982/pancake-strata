#!/bin/sh
# READ-ONLY probe. Writes only $D/results/hw-threads[-HHMMSS].txt (never overwrites). No sudo except the NOPASSWD dmidecode -t memory. No writes into /sys or /proc.
D=${D:-/home/dan/clone-of-d/pancake-box/leads-test}; R=$D/results
[ -d "$R" ] || { echo "no $R"; exit 2; }
OUT=$R/hw-threads.txt; [ ! -e "$OUT" ] || OUT=$R/hw-threads-$(date +%H%M%S).txt
rd(){ for f in "$@"; do printf "%s=" "$f"; cat "$f" 2>&1 | tr "\n" " "; echo; done; }
sec(){ echo; echo "== $*"; }
# lever 2b: where do the engine threads run (SMT sibling collisions, CCD split). Needs a RUNNING engine (largest RSS process > 4 GiB); samples 5 s.
main(){
echo "hw_threads $(date '+%F %T')"
PID=$(ps -eo pid=,rss= --sort=-rss | head -1 | awk '{print $1}'); RSS=$(ps -o rss= -p $PID | tr -d ' ')
echo "largest-RSS pid=$PID rss_kb=$RSS comm=$(cat /proc/$PID/comm)"
[ "${RSS:-0}" -gt 4000000 ] || { echo "NO_ENGINE_RUNNING (largest RSS < 4 GiB); rerun while a stage runs"; return 0; }
rd /proc/$PID/limits 2>/dev/null | head -0; grep -E 'Max locked|Max open' /proc/$PID/limits
grep -E 'Threads|VmRSS|VmLck|Cpus_allowed_list|AnonHuge' /proc/$PID/status
grep -E 'AnonHugePages|Rss|Pss_Anon|Locked' /proc/$PID/smaps_rollup 2>&1
sec nice-ionice; ps -o pid,ni,cls,pri,comm -p $PID; ionice -p $PID 2>&1
snap(){ for t in /proc/$PID/task/*; do tid=${t##*/}; [ -r $t/stat ] || continue; cm=$(cat $t/comm | tr ' ' '_'); sed 's/^.*) //' $t/stat | awk -v tid=$tid -v cm="$cm" '{print tid, cm, $37, $12+$13}'; done | sort; }
snap > $R/.hw-thr-a.$$ 2>/dev/null; sleep 5; snap > $R/.hw-thr-b.$$ 2>/dev/null
sec threads-last-cpu-and-cpu-ticks-in-5s
echo "tid comm lastcpu core siblingmin ccd dticks"
join $R/.hw-thr-a.$$ $R/.hw-thr-b.$$ 2>/dev/null | awk '{d=$7-$4; print $1,$2,$6,d}' | while read tid comm cpu d; do core=$(cat /sys/devices/system/cpu/cpu$cpu/topology/core_id 2>/dev/null); sib=$(cat /sys/devices/system/cpu/cpu$cpu/topology/thread_siblings_list 2>/dev/null); l3=$(cat /sys/devices/system/cpu/cpu$cpu/cache/index3/shared_cpu_list 2>/dev/null | cut -c1-5); echo "$tid $comm cpu$cpu core$core sib[$sib] l3[$l3] $d"; done | sort -k7 -n -r | head -40
rm -f $R/.hw-thr-a.$$ $R/.hw-thr-b.$$
sec busy-threads-sharing-a-physical-core
echo "(a core with two busy engine threads = SMT sibling collision; read the table above: same core id twice with dticks > 50)"
sec context-switches-per-s-all-threads-5s
ctx(){ cat /proc/$PID/task/*/status 2>/dev/null | awk '/^voluntary_ctxt_switches/{v+=$2} /^nonvoluntary_ctxt_switches/{n+=$2} END{print v, n}'; }
c1=$(ctx); sleep 5; c2=$(ctx); echo "$c1 $c2" | awk '{print "voluntary", ($3-$1)/5, "/s nonvoluntary", ($4-$2)/5, "/s (nonvoluntary = preempted)"}'
}

main "$@" > "$OUT" 2>&1; cat "$OUT"; echo "HW_DONE probe=threads out=$OUT"
