#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
grep -n -E 'REGIME|SLOW|abort|ABORT|Traceback|Error|error|killed|SIGTERM|exited|void|VOID|rep 0|STARTDIAG|cold' results/nbtrio-iq2xs.stdout | cut -c1-240 | head -30
echo ---; grep -c . results/nbtrio-iq2xs.stdout
