#!/bin/sh
# read-only checks for the tail4/tail4r gates (no GPU, no engine)
D=/home/dan/clone-of-d/pancake-box/leads-test
T=$D/dev27wt
for f in tools/pancake/quality_gate.py tools/pancake/task_gate.py tools/pancake/abtest.py bench/tasks/default.json configs/pancake/flashnext-iq2_xs-v0223-stock-hip.json; do [ -f $T/$f ] && echo "OK $f" || echo "MISSING $f"; done
ls -la $D/p24wt/bench/quality/set-v2.json $D/gates-iq3s/repo-history.json
grep -c -- "--near-tie" $T/tools/pancake/quality_gate.py
grep -n -- "--no-base-repeat\|--tasks-only\|--limit" $T/tools/pancake/task_gate.py | head -5
grep -n "core-10.0" $T/tools/pancake/quality_gate.py $T/tools/pancake/task_gate.py | head
grep -n "def rocm_root_for_config\|def neutralise_stale_table" $T/tools/pancake/abtest.py
echo ---- engine source proof lines
grep -rn "route tail skip\|route tail renorm\|ROUTE_TAIL_RENORM=1 is ON\|ROUTE_TAIL_SKIP=" $T/terminal --include=*.cpp --include=*.hpp --include=*.cu 2>/dev/null | cut -c1-200 | head -12
echo ---- trn summary proof
grep -n "PROOF\|tail experts\|renorm rows" $D/trn/trn_summary.py | head -30
echo ---- tl_tg history result
ls $D/results | grep -E "^tl-iq2|^nbtl-iq2|tl-iq2" | head
echo ---- trnscreen counters and dev27 head
head -3 $D/results/nbmake-dev27-head.txt; head -3 $D/results/nbmake-pos27-head.txt
df -BG /home/dan/clone-of-d | tail -1
free -g | head -2
grep -E "AnonHugePages|HugePages_" /proc/meminfo | head -3
echo ---- state
ls $D/state | grep -E "nbkvw-c-orn|nbtrnscreen"
tail -4 $D/run.log
