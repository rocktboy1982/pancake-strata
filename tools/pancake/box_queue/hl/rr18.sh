#!/bin/sh
cd /home/dan/clone-of-d/pancake-box/leads-test
ls -t results | grep -i rcnr-iq2xs | head -6
f=$(ls -t results/rcnr-iq2xs*summary* results/rcnr-iq2xs*txt 2>/dev/null | head -1); echo "FILE $f"
[ -n "$f" ] && grep -E 'RC_VERDICT|VERDICT|%|pos|rc ' "$f" | tail -n 30 | cut -c1-230
tail -n 14 out/rcnr-iq2xs.log | cut -c1-230
