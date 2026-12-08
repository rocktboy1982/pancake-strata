#!/bin/sh
# wait for a GAP between stages (last run.log event END/FAIL, no rd_run process, no LEADS_PAUSE), then undo memory policy P1 (owner click 2026-12-07: undo P1, re-measure). Idempotent, reversible (apply P1 again).
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
end=$(( $(date +%s) + 14400 ))
echo "mpundo start $(date '+%F %T')"
[ -f hl/ftcp/mem_policy.saved ] || { echo "NO SAVED FILE: abort"; exit 3; }
cat hl/ftcp/mem_policy.saved
while [ $(date +%s) -lt $end ]; do
  last=$(grep -E ' (START|END|FAIL) ' run.log | tail -n 1)
  case "$last" in
    *" END "*|*" FAIL "*)
      if [ "$(ps -eo args | grep -c '[r]d_run.sh')" = 0 ] && [ ! -e LEADS_PAUSE ]; then
        echo "GAP at $(date '+%F %T'); last: $last"
        sh hl/ft/mem_policy.sh undo 2>&1 | tail -n 12
        echo "UNDONE $(date '+%F %T')"
        sh hl/ft/mem_policy.sh status 2>&1 | head -n 12
        exit 0
      fi;;
  esac
  sleep 1
done
echo "mpundo gave up $(date '+%F %T')"
