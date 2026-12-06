D=/home/dan/clone-of-d/pancake-box/leads-test
S=$D/stages.txt
sed -n '512,519p' $S
grep -n "nbmake-pos27-102\|nbmemfix-" $S | head -5 | cut -c1-250
ls -la $D/nb102 $D/nb102x 2>&1 | head -30
ls $D/pos27wt/bench/specs | grep -E "19(1[0-9]|0)" | head -30
ls $D | grep -E "^(wt|rc27wt|nbq|p24wt|pos27wt|dev27wt|up27wt)"
cd $D/p24wt 2>/dev/null && git log -1 --oneline 2>&1 | head -2
