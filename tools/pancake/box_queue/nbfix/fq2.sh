#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
python3 hl/fixq.py
# move the second void qg results aside (kept) + the failed marker
for f in results/gp-q20-qg results/gp-q20-qg-* results/gp-q20-qg.*; do
  [ -e "$f" ] || continue
  case "$f" in *.void-*) continue;; esac
  mv "$f" "$f.void-10.0-gate-1840" && echo "moved $f"
done
[ -e state/gp-q20-qg.failed ] && mv state/gp-q20-qg.failed state/gp-q20-qg.failed.void-qgate-1840 && echo marker renamed
grep -n '^gp-q20-qg' stages.txt | cut -c1-120
grep -E 'START|END|FAIL' run.log | tail -2 | cut -c1-100
