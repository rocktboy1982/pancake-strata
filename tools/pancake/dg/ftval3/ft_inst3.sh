# usage: sh ft_inst3.sh dry | real
D=/home/dan/clone-of-d/pancake-box/leads-test
date
tail -3 $D/run.log | cut -c1-120
n=0; while IFS= read -r l; do n=$((n+1)); nm=${l%%|*}; [ "$nm" = nbposinkscreen ] && echo "nbposinkscreen at line $n: done=$([ -e $D/state/$nm.done ] && echo y || echo n) failed=$([ -e $D/state/$nm.failed ] && echo y || echo n)"; done < $D/stages.txt
last=$(grep -v '^#' $D/stages.txt | grep -v '^$' | tail -1 | cut -d'|' -f1); echo "last real line: $last"
if [ "$1" = dry ]; then
  python3 $D/pf/qinstall.py --tag ftv3 --lines $D/hl/ftval3.lines --expect-last "$last" --after nbposinkscreen --dry-run
else
  mkdir $D/hl/stages.lock || { echo "LOCK busy"; exit 3; }
  python3 $D/pf/qinstall.py --tag ftv3 --lines $D/hl/ftval3.lines --expect-last "$last" --after nbposinkscreen; rc=$?
  rmdir $D/hl/stages.lock
  echo "qinstall rc=$rc"
  grep -n -B1 -A1 '^ftval3|' $D/stages.txt | cut -c1-200
  echo "UNDO: python3 $D/pf/qinstall.py --tag ftv3 --undo"
fi
