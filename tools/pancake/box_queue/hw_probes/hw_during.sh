#!/bin/sh
# READ-ONLY: waits (poll every 10 s, max 1800 s) until an engine-sized process (largest RSS > 4 GiB) exists, lets it settle 120 s, then runs the thread map, the idle-state delta (20 s) and the IO window (20 s).
# Uses ps only. usage: sh hw_during.sh   (normally started detached by hw_during_bg.sh)
D=${D:-/home/dan/clone-of-d/pancake-box/leads-test}; H=$D/hl; t=0
while [ $t -lt 1800 ]; do
  r=$(ps -eo rss= --sort=-rss | head -1 | tr -d ' ')
  [ "${r:-0}" -gt 4000000 ] && break
  sleep 10; t=$((t+10))
done
[ "${r:-0}" -gt 4000000 ] || { echo "no engine within 1800 s"; exit 3; }
sleep 120
sh $H/hw_threads.sh > /dev/null 2>&1
sh $H/hw_cstate.sh 20 > /dev/null 2>&1
sh $H/hw_io.sh 20 > /dev/null 2>&1
echo "hw_during done"
