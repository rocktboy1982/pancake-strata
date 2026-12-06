D=/home/dan/clone-of-d/pancake-box/leads-test
ls -d $D/ftval3 $D/results/ftval3* $D/results/ftval3c* 2>&1 | head
ls -la $D/dev27wt/tools/pancake/ | grep -E "abtest_ft|ft_abort|ft_dv" 
ls $D/stages.txt.bak-* | tail -3
tail -c 300 $D/stages.txt | cat -A | tail -2 | cut -c1-200
ls $D/ft/ft_sum.py $D/ft/ft_envsample.sh $D/pf/pf_harness_args.py $D/nb102/rd_run.sh
sha1sum $D/dev27wt/tools/pancake/abtest_ft.py
