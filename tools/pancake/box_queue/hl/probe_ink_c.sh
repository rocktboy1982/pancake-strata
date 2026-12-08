#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
O=$D/hl/probe_ink_c.out
{
printf 'abcdefgh' > $D/tmp/pc_a; printf 'abcdXfgh' > $D/tmp/pc_b; printf 'abcd' > $D/tmp/pc_c
echo "cmp plain:"; cmp $D/tmp/pc_a $D/tmp/pc_b; echo "cmp -l:"; cmp -l $D/tmp/pc_a $D/tmp/pc_b; echo "cmp prefix:"; cmp -l $D/tmp/pc_a $D/tmp/pc_c; echo "rc=$?"
rm -f $D/tmp/pc_a $D/tmp/pc_b $D/tmp/pc_c
for t in ionice stat nice rsync mv ln readlink df sha256sum; do printf '%s ' $t; command -v $t || echo MISSING; done
echo "mv -T:"; mv --version | head -1
echo "== stage state dir"; ls $D/state | tail -15; ls $D/state | wc -l
echo "== waiter"; ls $D/*.sh | head -30; ps -eo pid,etimes,args | grep -E "leads-run|stage|sh " | grep -v grep | cut -c1-220 | head
echo "== results hddpark.log head"; head -5 $D/results/hddpark.log | cut -c1-200
echo "== q20 queue tail"; tail -3 $D/state/*.done 2>/dev/null | head -0
} > $O 2>&1
