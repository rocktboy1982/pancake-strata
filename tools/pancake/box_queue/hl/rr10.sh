#!/bin/sh
cd /home/dan/clone-of-d/pancake-box/leads-test/results/pr2
wc -l smoke-report.txt
head -n 70 smoke-report.txt | cut -c1-230
