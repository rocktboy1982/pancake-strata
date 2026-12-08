D=/home/dan/clone-of-d/pancake-box/leads-test
date
echo "--- stages.txt lines (n, name) around ftval/nbposink and the running stage"
n=0; while IFS= read -r l; do n=$((n+1)); nm=${l%%|*}; d=no; [ -e $D/state/$nm.done ] && d=done; [ -e $D/state/$nm.failed ] && d=failed; echo "$n $nm $d"; done < $D/stages.txt > /tmp/ft_q.out
grep -n -E "ftval|nbposink|nbpos-ink|ftv" /tmp/ft_q.out
echo "--- first 12 not done/failed"
awk '$3=="no"' /tmp/ft_q.out | head -14
echo "--- total lines"; wc -l < /tmp/ft_q.out
echo "--- run.log tail"; tail -6 $D/run.log | cut -c1-200
echo "--- tools"; ls $D/hl | grep -i -E "qinstall|pf_stage|preflight|pf_|install" | head -20
ls $D/pf 2>/dev/null | head -30
echo "--- stage lines ftval"; grep -n -E "^(ftval|nbmemfix-ftv|nbposink|mempol)" $D/stages.txt | cut -c1-260
echo "--- lock"; ls -d $D/hl/stages.lock 2>&1
