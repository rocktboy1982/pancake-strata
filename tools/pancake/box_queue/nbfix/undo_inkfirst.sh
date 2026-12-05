#!/bin/sh
# owner 2026-12-05: 'stop with the consolidation': put the positives Inkling stages back to their place in the pack order (undo of hl/ink_first.py) ONLY if none of them started and stages.txt differs from the backup only by the order.
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
last=$(grep -E ' START | END | FAIL ' run.log | tail -n 1); echo "last: $last"
for n in nbposinkbin nbpos-ink-unpark nbposinksmoke nbposinkscreen; do
  [ -e state/$n.done ] || [ -e state/$n.failed ] && { echo "ABORT: $n has a marker"; exit 1; }
  case "$last" in *"START $n"*) echo "ABORT: $n is running"; exit 1;; esac
done
sort stages.txt > /tmp/s_now.$$; sort stages.txt.bak-inkfirst > /tmp/s_bak.$$
if cmp -s /tmp/s_now.$$ /tmp/s_bak.$$; then cp stages.txt.bak-inkfirst stages.txt.tmp && mv stages.txt.tmp stages.txt && echo "restored the pack order (Inkling positives stages back at the end)"; else echo "ABORT: stages.txt differs from the backup beyond the order"; fi
rm -f /tmp/s_now.$$ /tmp/s_bak.$$
grep -n -E '^(nbposinkbin|nbft-q4-p1)\|' stages.txt | cut -c1-40
