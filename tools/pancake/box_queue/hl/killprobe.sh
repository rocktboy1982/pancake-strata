#!/bin/sh
echo "sh is: $(readlink -f /bin/sh)"
t1() { setsid nice -n 10 sh -c "sleep 33.3; echo done" > /dev/null 2>&1 & P1=$!; sleep 1; }
chk() { sleep 1; echo "$1 -> leader: $(ps -o stat= -p $P1 | tr -d ' ') (empty or Z = dead)  sleepers: $(pgrep -f '[s]leep 33.3' | wc -l)"; kill -9 $P1 2>/dev/null; for q in $(pgrep -f '[s]leep 33.3'); do kill -9 $q; done; sleep 1; }
t1; kill -TERM -- "-$P1" 2>/dev/null;  chk "dash builtin: kill -TERM -- -PID"
t1; kill -TERM "-$P1" 2>/dev/null;     chk "dash builtin: kill -TERM -PID"
t1; kill -s TERM -- "-$P1" 2>/dev/null; chk "dash builtin: kill -s TERM -- -PID"
t1; kill -15 "-$P1" 2>/dev/null;       chk "dash builtin: kill -15 -PID"
t1; /bin/kill -TERM -- "-$P1" 2>/dev/null; chk "/bin/kill -TERM -- -PID"
