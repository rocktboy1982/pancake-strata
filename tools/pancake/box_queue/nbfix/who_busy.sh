#!/bin/sh
# read-only: which non-waiter processes look like a foreign test run (the waiter kills its stage when it sees one)
D=/home/dan/clone-of-d/pancake-box/leads-test
date +%T
grep -n -E '^PAT=|PAT=' $D/leads-run.v3.sh | head -3 | cut -c1-400
ps -eo pid,ppid,etime,pcpu,args | grep -E 'abtest|strata|ctest|ninja|cmake|clang|bench-|quality_gate|server.py|force_check|replay_turns|build.sh|smoke.py|task_gate' | grep -v -E 'grep|who_busy' | cut -c1-230 | head -12
grep -E 'START|END|FAIL|INTERRUPT' $D/run.log | tail -3 | cut -c1-110
