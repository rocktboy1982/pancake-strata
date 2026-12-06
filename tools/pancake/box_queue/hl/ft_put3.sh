# one-time staging of the fixed driver copy (NEW files next to the old copy; the stock driver file is never touched) - run on the box: sh $D/hl/ft_put3.sh
D=/home/dan/clone-of-d/pancake-box/leads-test
T=$D/dev27wt/tools/pancake
S=$D/ftval3
set -e
[ "$(sha1sum $S/drv2.pys | cut -d' ' -f1)" = 12283f071a3decbe33ea7b103b2e3f7081970c49 ] || { echo "sha mismatch drv2"; exit 2; }
[ "$(sha1sum $S/ft_abort_rule.py | cut -d' ' -f1)" = 102b7c74c4045856ae52e88c342f81fafe50d8e6 ] || { echo "sha mismatch rule"; exit 2; }
[ ! -e $T/abtest_ft2.py ] || { echo "exists: abtest_ft2.py"; exit 2; }
[ ! -e $T/ft_abort_rule.py ] || { echo "exists: ft_abort_rule.py"; exit 2; }
cp $S/drv2.pys $T/abtest_ft2.py
cp $S/ft_abort_rule.py $T/ft_abort_rule.py
rm -f $S/drv2.pys
sha1sum $T/abtest_ft2.py $T/ft_abort_rule.py
python3 -m py_compile $T/abtest_ft2.py $T/ft_abort_rule.py && echo py_compile ok
rm -rf $T/__pycache__/abtest_ft2.* $T/__pycache__/ft_abort_rule.* 2>/dev/null
echo "UNDO: rm $T/abtest_ft2.py $T/ft_abort_rule.py"
