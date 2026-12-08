D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
sh pf/pf_stage.sh --queue --from pf27cmpo -v 2>&1 | grep -i -B1 -A6 "pf27cmp" | head -60
echo ---; sh pf/pf_stage.sh --queue --from pf27cmpo 2>&1 | tail -3
