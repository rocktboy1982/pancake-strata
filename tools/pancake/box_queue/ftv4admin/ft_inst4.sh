# usage: sh ft_inst4.sh dry | real      (qinstall tag ftv4: insert-only after pf27cmpq2, before nbmake-mq27w-102; edit lock hl/stages.lock; qinstall writes stages.txt.bak-ftv4)
D=/home/dan/clone-of-d/pancake-box/leads-test
date
tail -3 $D/run.log | cut -c1-120
last=$(grep -v '^#' $D/stages.txt | grep -v '^$' | tail -1 | cut -d'|' -f1); echo "last real line: $last"
n=0; while IFS= read -r l; do n=$((n+1)); nm=${l%%|*}; case $nm in pf27cmpq2|nbmake-mq27w-102) echo "$nm at line $n: done=$([ -e $D/state/$nm.done ] && echo y || echo n) failed=$([ -e $D/state/$nm.failed ] && echo y || echo n)";; esac; done < $D/stages.txt
if [ "$1" = dry ]; then
  python3 $D/pf/qinstall.py --tag ftv4 --lines $D/ftv4admin/ftval4.lines --expect-last "$last" --after pf27cmpq2 --dry-run
else
  mkdir $D/hl/stages.lock || { echo "LOCK busy"; exit 3; }
  python3 $D/pf/qinstall.py --tag ftv4 --lines $D/ftv4admin/ftval4.lines --expect-last "$last" --after pf27cmpq2; rc=$?
  rmdir $D/hl/stages.lock
  echo "qinstall rc=$rc"
  grep -n -B1 -A1 '^ftval4|' $D/stages.txt | cut -c1-200
  echo "UNDO: mkdir $D/hl/stages.lock; python3 $D/pf/qinstall.py --tag ftv4 --undo; rmdir $D/hl/stages.lock"
fi
