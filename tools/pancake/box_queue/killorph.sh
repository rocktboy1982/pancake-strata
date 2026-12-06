#!/bin/sh
# kill the orphaned s538 screen processes by pid (only the pids passed)
for p in "$@"; do kill -TERM $p 2>/dev/null; done
sleep 8
for p in "$@"; do kill -KILL $p 2>/dev/null; done
sleep 2
echo killed
