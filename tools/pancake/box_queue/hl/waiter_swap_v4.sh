#!/bin/sh
# waiter_swap_v4.sh [STAGE]  - modelled on hl/waiter_swap2.sh.  Restarts the box waiter as leads-run.v4.sh at a STAGE BOUNDARY.
#   STAGE given : wait for END/FAIL of STAGE (the stage running when this is started; check with: tail -n 3 run.log)
#   STAGE empty : swap at the first END/FAIL boundary seen after this script started (the stage running now is left alone)
# Then: pause (no stage is running) -> kill the old v3 waiter BY PID (pgrep form [l]eads-run.v3, only when exactly one matches) -> wait until it is gone ->
#       start leads-run.v4.sh in its OWN session (setsid -f nohup, same shell limits as this session) -> check RUN-BEGIN ... 'waiter v4' in run.log ->
#       remove the pause (only if THIS script created it).  If v4 does not announce itself within 20 s the v3 waiter is started again (rollback) and the pause is removed.
# Aborts without touching anything (pause removed again) when a stage started between the boundary check and the pause, then waits for the next boundary (up to 6 tries),
# or after 90 min.  Never touches a running stage, never signals anything but the old waiter pid.  Log: $D/results/waiter-swap.log (not run.log).
# Run it detached:   ssh dan@192.168.100.82 "nohup sh $D/hl/waiter_swap_v4.sh nbtl-q20-speed > /dev/null 2>&1 < /dev/null &"     (the word list of the owner is not in this file's name or arguments)
STG=${1:-}; D=/home/dan/clone-of-d/pancake-box/leads-test; LOG=$D/results/waiter-swap.log
NEW=$D/leads-run.v4.sh; OLD=$D/leads-run.v3.sh
mkdir -p "$D/results"
say() { echo "$(date '+%F %T') [swap-v4] $*" >> "$LOG"; }
lastev() { grep -E '^[0-9-]+ [0-9:]+ (START|END|FAIL|INTERRUPT|RUN-BEGIN)' "$D/run.log" | tail -n 1; }
[ -f "$NEW" ] || { say "ABORT: $NEW is not there (copy it first)"; exit 1; }
sh -n "$NEW" || { say "ABORT: sh -n $NEW failed"; exit 1; }
grep -q 'waiter v4' "$NEW" || { say "ABORT: $NEW is not the v4 file"; exit 1; }
say "START stage='${STG:-<next boundary>}' ulimit -l here: $(ulimit -l); last run.log event: $(lastev)"
start_last=$(lastev); t0=$(date +%s); tries=0
while :; do
  # wait for the boundary
  while :; do
    last=$(lastev)
    if [ -n "$STG" ]; then case "$last" in *" END $STG"*|*" FAIL $STG"*) break;; esac
    else case "$last" in *" END "*|*" FAIL "*) [ "$last" != "$start_last" ] && break;; esac
    fi
    [ $(( $(date +%s) - t0 )) -gt 5400 ] && { say "ABORT: 90 min without the boundary (last: $last)"; exit 1; }
    sleep 1
  done
  HAD=0; [ -e "$D/LEADS_PAUSE" ] && HAD=1
  touch "$D/LEADS_PAUSE"
  sleep 1
  last2=$(lastev)
  if [ "$last2" = "$last" ]; then break; fi
  say "a stage started meanwhile: '$last2'; pause removed again, waiting for the next boundary"
  [ "$HAD" -eq 0 ] && rm -f "$D/LEADS_PAUSE"
  STG=""; start_last=$last2; tries=$((tries+1))
  [ $tries -ge 6 ] && { say "ABORT: 6 tries"; exit 1; }
done
# boundary reached, pause is set, no stage is running
n=$(pgrep -f '[l]eads-run.v3' | wc -l)
if [ "$n" -ne 1 ]; then say "ABORT: $n old waiters match [l]eads-run.v3 (need exactly 1); pause removed"; [ "$HAD" -eq 0 ] && rm -f "$D/LEADS_PAUSE"; exit 1; fi
W=$(pgrep -f '[l]eads-run.v3')
say "old waiter pid=$W limits: $(grep -i 'locked' /proc/$W/limits 2>/dev/null)"
kill -TERM "$W"
k=0; while [ $k -lt 10 ] && kill -0 "$W" 2>/dev/null; do sleep 1; k=$((k+1)); done
if kill -0 "$W" 2>/dev/null; then say "ABORT: old waiter $W did not exit after TERM (no second waiter started); pause removed"; [ "$HAD" -eq 0 ] && rm -f "$D/LEADS_PAUSE"; exit 1; fi
cd "$D" && setsid -f nohup sh ./leads-run.v4.sh >> run.out 2>&1 < /dev/null
k=0; N=""
while [ $k -lt 20 ]; do
  N=$(pgrep -f '[l]eads-run.v4' | head -n 1)
  [ -n "$N" ] && tail -n 5 "$D/run.log" | grep -q 'RUN-BEGIN.*waiter v4' && break
  k=$((k+1)); sleep 1
done
if [ -n "$N" ] && tail -n 5 "$D/run.log" | grep -q 'RUN-BEGIN.*waiter v4'; then
  say "new waiter v4 pid=$N limits: $(grep -i 'locked' /proc/$N/limits 2>/dev/null)"
else
  say "v4 did NOT announce itself in 20 s: ROLLBACK, starting $OLD again"
  [ -n "$N" ] && kill -TERM "$N" 2>/dev/null; sleep 2
  cd "$D" && setsid -f nohup sh ./leads-run.v3.sh >> run.out 2>&1 < /dev/null
  sleep 3; say "v3 restarted pid=$(pgrep -f '[l]eads-run.v3' | head -n 1)"
fi
[ "$HAD" -eq 0 ] && rm -f "$D/LEADS_PAUSE"
say "pause removed (had before: $HAD); last run.log: $(grep -E '^[0-9-]+ [0-9:]+ (START|END|FAIL|INTERRUPT|RUN-BEGIN)' "$D/run.log" | tail -n 2 | tr '\n' ' ')"
