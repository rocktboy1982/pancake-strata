#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
for f in results/gp-q20-qg* results/gp-q20-tg* results/wbg-gates* results/gp-gates*; do
  [ -e "$f" ] || continue
  case "$f" in *.void-*) continue;; esac
  mv "$f" "$f.void-10.0-1745" && echo "moved $f"
done
ls state | grep -E 'gp-q20-(tg|qg)'
rm -f LEADS_PAUSE; sleep 25
grep -E 'START|END|FAIL|PAUSE|RESUME' run.log | tail -3 | cut -c1-110
