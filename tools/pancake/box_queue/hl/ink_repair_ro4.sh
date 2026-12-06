#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
grep -E "^(inkpark|q20ret|q20base|q20flags|inktune|inktunebench|inklaunchprobe|inkvkbench)\|" $D/stages.txt | cut -c1-700
echo ======; cat $D/q20/hddpark.sh | head -40; echo =====; cat $D/q20/q20ret.sh | head -30
