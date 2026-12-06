#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
ls -l $D/devwt/tools/pancake/task_gate.py $D/devwt/bench/tasks/default.json 2>&1 | cut -c1-150
ls $D/inkling/cap $D/inkling/all 2>&1 | head -20
ls -l /home/dan/clone-of-d/Strata-data/inkling2-mini/ | cut -c1-150 | head -20
cmp $D/p24wt/terminal/serve/server.py $D/wt/terminal/serve/server.py && echo "server.py p24wt==wt"
git -C $D/wt cat-file -t 146df3c468739147f520ac3816de806f71232571 2>&1 | head -1
git -C $D/wt cat-file -t 8aa1611e69096cfa949da64c5503a4e18b712e78 2>&1 | head -1
ls -l --time-style=+%F_%T $D/build-p24/strata | cut -c1-120
git -C $D/p24wt log -1 --format=%cd 8aa1611e6
cat $D/results/ink/inkport1-head.txt
tail -5 $D/run.log 2>/dev/null | cut -c1-200; ls $D | grep -i "waiter\|queue\|stages\|LEADS" | head
