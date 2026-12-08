#!/bin/sh
# READ-ONLY: starts hw_during.sh detached and returns at once (stage line placed BEFORE a decode stage).
D=${D:-/home/dan/clone-of-d/pancake-box/leads-test}
setsid nohup sh $D/hl/hw_during.sh > $D/results/hw-during.log 2>&1 < /dev/null &
echo "hw_during started (log $D/results/hw-during.log)"
