#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
grep -E 'tl-iq3-tgh (ecap|tail|GATE)|verdict:|GATE' results/tl-iq3-tgh.stdout | tail -n 10 | cut -c1-250
ulimit -l; id -un; cat /proc/$(pgrep -o -f 'leads-run.v3' | head -1)/limits 2>/dev/null | grep -i 'locked' 
ls /etc/security/limits.d 2>/dev/null | head -5
