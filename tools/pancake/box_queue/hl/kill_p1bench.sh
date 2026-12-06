#!/bin/sh
# stops the VOID inkport1bench (inkport1make failed: the port1 binary does not exist): kills ONLY the process tree under the explicit stage PIDs (no pkill -f)
tree() { for c in $(ps -o pid= --ppid "$1"); do tree "$c"; echo "$c"; done; }
P=$(ps -eo pid,args | grep -E '[i]nk_port1_bench.sh' | awk '{print $1}' | head -2)
echo "stage pids: $P"
for p in $P; do KIDS="$KIDS $(tree $p)"; done
echo "children: $KIDS"
for k in $KIDS $P; do kill -TERM "$k" 2>/dev/null; done
sleep 5
for k in $KIDS $P; do kill -0 "$k" 2>/dev/null && { echo "still alive $k"; kill -KILL "$k" 2>/dev/null; }; done
echo done
