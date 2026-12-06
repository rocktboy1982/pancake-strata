D=/home/dan/clone-of-d/pancake-box/leads-test
S=$D/stages.txt
date; wc -l $S; tail -2 $S | cut -c1-120
n=$(awk -F'|' '$1=="pf27cmpq"{print NR}' $S); echo pf27cmpq line $n
m=$(awk -F'|' '$1=="nbmake-mq27w-102"{print NR}' $S); echo mq27w line $m
awk -F'|' -v n="$n" 'NR>=n-14 && NR<=n+8 {print NR": "$1"|"$2}' $S
echo --- running
ls -t $D/state | head -8; ls $D/hl/*.lock $D/stages.lock 2>&1 | head
ls -d $D/rc $D/nb102r 2>&1
ls $D/nb | head -60
ls $D/pf
ls -d $D/hl/tv2 $D/hl/tv2/dg 2>&1
