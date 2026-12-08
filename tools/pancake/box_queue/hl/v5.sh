#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/results
for f in trnscreen-summary.txt trnscreen.pfverdict.txt gdnscr-iq2-summary.txt knscreen-micro-summary.txt knscreen-summary.txt knscreen.pfverdict.txt ft-iq3-w.summary.txt ft-iq3-w.pfverdict.txt ft-q36-d1.summary.txt ft-q36-d1.pfverdict.txt ft-q36-p1.summary.txt ft-q36-p1.pfverdict.txt ft-stack-iq2xs.pfverdict.txt; do echo "######## $f"; head -n 30 $f | cut -c1-190; done
