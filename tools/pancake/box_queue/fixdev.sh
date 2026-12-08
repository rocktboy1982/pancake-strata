#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
echo "== state"; ls state | grep -E 'devbuild|devctest|sc1|tg535|qg535'
echo "== run.log tail"; grep -E 'START|END|FAIL|INTERRUPT' run.log | tail -8 | cut -c1-90
echo "== processes of ours (sc1 / harness)"; ps -eo pid,ppid,etimes,args | grep -E 'ab[t]est|stra[t]a --serve|serve/serve[r]|replay_tur[n]s' | cut -c1-150
echo "== pause"; ls | grep PAUSE
