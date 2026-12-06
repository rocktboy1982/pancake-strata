#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
ls $D/results | grep -E "^q4|^q20|^ink(park|unpark)" | head -20; ls $D/results/q4 2>&1 | head; ls $D/q4 2>&1 | head -5
ls -l /home/dan/clone-of-d/Strata-data/inkling2-mini | head -12
ls -l /home/dan/clone-of-d/Strata-data/mtp | head; ls /home/dan/clone-of-d/Strata-data/packs/q2_0 | head -3
ls $D/state 2>&1 | head -20; cat $D/stages.txt | tail -n 3 | cut -c1-200
ls $D/hl | grep -i -E "memfix|buddy|fp|regime|fingerprint" | head
ls $D/bin | head -20
free -g | head -2; ulimit -l; nproc
ls /home/dan/clone-of-d/Strata-data/models/IQ3_S | head -3; ls /home/dan/clone-of-d/src/Strata-win/.venv/bin/python
