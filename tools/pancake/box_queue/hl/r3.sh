#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
awk '/^started=2026-12-05 20:18/{f=1} f' out/gp-q20-qg.log | sed -n 1,8p | cut -c1-240
ls -la --time-style=+%T results/gp-q20-qg | head -6
