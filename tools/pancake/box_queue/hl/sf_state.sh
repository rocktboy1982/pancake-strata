D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
echo "== stages.txt lines naming pf27 / specs 191x"
grep -n "pf27\|191[2-7]" stages.txt | cut -c1-260
echo "== state markers"
ls -la state | grep -i "pf27" 
echo "== run.log START lines (tail) and any pf27c"
ls *.log 2>/dev/null | head
for f in run.log out/run.log; do [ -f $f ] && { echo "-- $f"; grep -a "START" $f | tail -6 | cut -c1-200; grep -a "pf27c" $f | tail -8 | cut -c1-200; }; done
echo "== results/pf27c*"; ls -d results/pf27c* 2>/dev/null
echo "== waiter/proc"; ps -eo pid,etime,args | grep -i "[w]aiter\|[r]un_stage\|pf27" | cut -c1-200
echo "== pf_stage"; ls -la pf/ 2>/dev/null | head -20
echo "== bak exists?"; ls pf27/specs/
