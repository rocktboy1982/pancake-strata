R=/home/dan/clone-of-d/pancake-box/leads-test/results
D=$R/pf27orn
for a in orn-def orn-pfg orn-rq-fa; do echo "=== $a"; cut -c1-300 $D/$a-r0-a0.engine.log; done
echo "=== pf27tim"; ls $R/pf27tim | head -20
