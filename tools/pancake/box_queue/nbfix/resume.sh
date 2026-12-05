#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
for f in results/cl-pass-scr results/cl-pass-scr.exe.sha1 results/cl-pass-scr.set.json results/cl-pass-scr.stdout results/pass-scr.rd-binary.txt; do [ -e $f ] && mv $f $f.partial-1215 && echo "moved $f"; done
rm -f LEADS_PAUSE; ls LEADS_PAUSE 2>&1 | head -1
sleep 25
grep -E 'START|END|FAIL|INTERRUPT' run.log | tail -4 | cut -c1-110
