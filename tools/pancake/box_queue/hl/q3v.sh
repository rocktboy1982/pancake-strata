#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
echo "## summary"; cut -c1-230 results/gp-q20-qg3-summary.txt
echo "## proof"; awk '/^started=2026-12-06 01:16/{f=1} f' out/gp-q20-qg3.log | grep -E 'hipBLASLt table|RD_PROOF|RT_PROOF|RD_DONE|rd-watch|WOULD|watch' | cut -c1-200
ls results/nb | grep -E 'qg3.*watch' | head; for f in results/nb/gp-q20-qg3.rd-watch*; do [ -f "$f" ] && { echo "-- $f"; tail -n 6 "$f" | cut -c1-200; }; done
echo "## q2hpwr start"; tail -n 5 out/q2hpwr.log 2>/dev/null | cut -c1-200
