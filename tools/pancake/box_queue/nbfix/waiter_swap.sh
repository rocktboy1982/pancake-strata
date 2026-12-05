#!/bin/sh
# waiter_swap.sh: restart the waiter at a STAGE BOUNDARY so it runs with the new memlock limit (owner 2026-12-05: sudo tee wrote 'dan - memlock unlimited').
# waits for END/FAIL of $STG (the stage running when this was written), then: pause (no stage is running), kill the waiter loop BY PID, start a new waiter in THIS session (new limits), remove the pause.
# aborts without touching anything if the last run.log line is not END/FAIL of $STG (a different stage started) or after 90 min.
STG=${1:-nbtrio-iq2xs}; D=/home/dan/clone-of-d/pancake-box/leads-test; LOG=$D/results/waiter-swap.log
say() { echo "$(date '+%F %T') $*" >> $LOG; }
say "START ulimit -l here: $(ulimit -l)"
n=0
while [ $n -lt 1080 ]; do
  last=$(grep -E 'START|END|FAIL|INTERRUPT' $D/run.log | tail -n 1)
  case "$last" in *"END $STG"*|*"FAIL $STG"*) break;; esac
  n=$((n+1)); sleep 5
done
last=$(grep -E 'START|END|FAIL|INTERRUPT' $D/run.log | tail -n 1)
case "$last" in *"END $STG"*|*"FAIL $STG"*) :;; *) say "ABORT: last line is '$last'"; exit 1;; esac
touch $D/LEADS_PAUSE
last2=$(grep -E 'START|END|FAIL|INTERRUPT' $D/run.log | tail -n 1)
[ "$last2" = "$last" ] || { say "ABORT: a stage started meanwhile: '$last2'; removing my pause"; rm -f $D/LEADS_PAUSE; exit 1; }
W=$(pgrep -o -f 'sh ./leads-run.v3.sh')
say "old waiter pid=$W limits: $(grep -i 'locked' /proc/$W/limits 2>/dev/null)"
[ -n "$W" ] && kill -TERM $W
sleep 3
cd $D && setsid -f nohup sh ./leads-run.v3.sh >> run.out 2>&1 < /dev/null
sleep 3
N=$(pgrep -o -f 'sh ./leads-run.v3.sh')
say "new waiter pid=$N limits: $(grep -i 'locked' /proc/$N/limits 2>/dev/null)"
rm -f $D/LEADS_PAUSE
say "pause removed; last run.log: $(grep -E 'START|END|FAIL|INTERRUPT|RUN-BEGIN' $D/run.log | tail -n 2 | tr '\n' ' ')"
