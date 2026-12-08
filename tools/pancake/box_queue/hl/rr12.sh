#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
grep -E 'GAP|UNDONE|min_free|watermark_scale|watermark_boost' hl/mpundo_gap.out | head -8 | cut -c1-140
ls -t results | grep -i -E 'posinkscreen|pr2' | head -6
f=$(ls -t results/pr2/*screen* results/*posinkscreen* 2>/dev/null | head -1); echo "FILE $f"
[ -n "$f" ] && tail -n 45 "$f" | cut -c1-250
tail -n 12 out/nbposinkscreen.log | cut -c1-250
