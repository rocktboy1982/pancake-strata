D=/home/dan/clone-of-d/pancake-box/leads-test
grep -E '^(s500|s500proof)\|' $D/stages.txt | cut -c1-900
ls $D/p24wt/configs/pancake/ $D/poswt/configs/pancake 2>/dev/null | head -30
ls $D/results | grep -i s500 | head
