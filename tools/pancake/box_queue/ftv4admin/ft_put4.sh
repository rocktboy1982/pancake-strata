# one-time staging of the redo-anchor driver copy (NEW files next to the old ones; the stock driver and the ftval3 files are never touched) - run on the box: sh $D/ftv4admin/ft_put4.sh
D=/home/dan/clone-of-d/pancake-box/leads-test
T=$D/dev27wt/tools/pancake
S=$D/ftval4
set -e
[ "$(sha1sum $S/drv3.pys | cut -d' ' -f1)" = f5e3bce9d5ece08b4a75e3480ea7173ef356310c ] || { echo "sha mismatch drv3"; exit 2; }
[ "$(sha1sum $S/ft_abort_rule3.py | cut -d' ' -f1)" = aaf6673cc5093e508d64c5fb576b750604234fd7 ] || { echo "sha mismatch rule3"; exit 2; }
[ ! -e $T/abtest_ft3.py ] || { echo "exists: abtest_ft3.py"; exit 2; }
[ ! -e $T/ft_abort_rule3.py ] || { echo "exists: ft_abort_rule3.py"; exit 2; }
cp $S/drv3.pys $T/abtest_ft3.py
cp $S/ft_abort_rule3.py $T/ft_abort_rule3.py
rm -f $S/drv3.pys
sha1sum $T/abtest_ft3.py $T/ft_abort_rule3.py
python3 -m py_compile $T/abtest_ft3.py $T/ft_abort_rule3.py && echo py_compile ok
rm -f $T/__pycache__/abtest_ft3.* $T/__pycache__/ft_abort_rule3.* 2>/dev/null
echo "UNDO: rm $T/abtest_ft3.py $T/ft_abort_rule3.py"
