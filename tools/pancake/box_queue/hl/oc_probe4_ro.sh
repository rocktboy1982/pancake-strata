#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
C=/home/dan/clone-of-d
echo "== models"; ls $C/models $C/Strata-data $C/Strata-data/models $C/Strata-data/models-new $C/Strata-data/packs 2>&1 | head -80
echo "== inkling dir"; ls $D/inkling 2>&1 | head -60
echo "== configs on box"; ls $D/p24wt/configs/pancake 2>&1 | head -60
echo "== ink exe"; ls -l $D/build-p24/strata* $D/build-p24/src/inkling2 2>&1 | head; ls $D/build-p24-102 | head -30
echo "== results dirs"; ls -d $D/results/ink* 2>/dev/null | head; ls $D/results | grep -i -E "^(cmp|ink|tg|qg)" | head -30
echo "== df"; df -h $C /mnt/pancake / 2>&1 | head; mount | grep -i -E "pancake|clone-of-d|nvme|sd" | head
echo "== sampler/fingerprint helpers"; ls $D/hl | head -80; cat /proc/buddyinfo | head -4; grep -E "compact_stall|compact_success" /proc/vmstat
