#!/bin/sh
# nbcl-pass: its 16:29 run (ROCm 10.0 env: VOID by the proof) left results/cl-pass-scr*: move them aside (kept) so a later rerun works. The .failed marker STAYS (the stage would run between gp-q20ret and gp-mf-b with a hot page cache: re-add it at the end of the queue later).
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
for f in results/cl-pass-scr results/cl-pass-scr-summary.txt results/cl-pass-scr.exe.sha1 results/cl-pass-scr.rc results/cl-pass-scr.stdout results/cl-pass-scr.set.json results/cl-pass-scr.jsonl results/pass-scr.rd-binary.txt; do [ -e $f ] && mv $f $f.void-10.0-1700 && echo "moved $f"; done
