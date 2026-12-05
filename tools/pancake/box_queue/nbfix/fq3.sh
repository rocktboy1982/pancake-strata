#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
. ./env-pos27-102q.sh
$ABTEST_PYTHON tools/pancake/quality_gate.py --help 2>&1 | head -n 3 | cut -c1-160
cd $D
for f in results/gp-q20-qg results/gp-q20-qg-* results/gp-q20-qg.*; do
  [ -e "$f" ] || continue
  case "$f" in *.void-*) continue;; esac
  mv "$f" "$f.void-libdirs-2000" && echo "moved $f"
done
[ -e state/gp-q20-qg.failed ] && mv state/gp-q20-qg.failed state/gp-q20-qg.failed.void-libdirs-2000 && echo marker renamed
