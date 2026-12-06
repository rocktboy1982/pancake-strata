D=/home/dan/clone-of-d/pancake-box/leads-test
date; df -h /home/dan/clone-of-d | tail -1
ls -d $D/hl/stages.lock 2>&1
wc -l $D/hl/stages.txt 2>&1; ls $D | head -80
tail -3 $D/hl/stages.txt | cut -c1-160
echo ---names
awk -F'|' '{print NR": "$1}' $D/hl/stages.txt | grep -n "" | sed -n '1,0p'
n=$(awk -F'|' '$1=="pf27cmpq"{print NR}' $D/hl/stages.txt); echo pf27cmpq line $n
awk -F'|' -v n="$n" 'NR>=n-6 && NR<=n+22 {print NR": "$1"|"$2}' $D/hl/stages.txt
ls $D/state 2>&1 | head -30
ls -d $D/build-p24-102 $D/build-up27-102 $D/build-pos27-102 $D/build-dev27-102 $D/pos27wt $D/dev27wt $D/p24wt $D/rc $D/nb102 $D/nb102r $D/nb $D/pf 2>&1
