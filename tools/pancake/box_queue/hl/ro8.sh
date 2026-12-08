D=/home/dan/clone-of-d/pancake-box/leads-test
ls -la /home/dan/clone-of-d/Strata-data/models/Q2_0/ | head -5
ls $D/state | grep -E "q20|nbposinkscreen|ftval3|nbmake-kn27"; ls $D/state | wc -l
df -BG /home/dan/clone-of-d | tail -1
cat $D/results/nb/nbtest.log 2>/dev/null | tail -5
cat $D/rc27wt 2>&1 | head -1; ls -d $D/rc27wt $D/build-rc27* 2>&1
ps -eo pid,etime,cmd | grep -E "waiter|stage" | grep -v grep | cut -c1-200 | head
