#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
date '+%F %T'; df -h /home/dan/clone-of-d | tail -1 | tr -s ' ' | cut -d' ' -f4
grep -E 'START|END|FAIL' run.log | tail -6 | cut -c1-110
tot=0; done_=0; failed=0; pend=0; held=0
grep -v '^#' stages.txt | grep -v '^$' | cut -d'|' -f1 > /tmp/st_names.txt
tot=$(wc -l < /tmp/st_names.txt)
while read n; do
  if [ -f state/$n.done ]; then done_=$((done_+1)); elif [ -f state/$n.failed ]; then failed=$((failed+1)); else pend=$((pend+1)); echo $n >> /tmp/st_pend.txt; fi
done < /tmp/st_names.txt
echo "TOTAL $tot DONE $done_ FAILED $failed PENDING $pend"
echo "held lines: $(grep -v '^#' stages.held.txt 2>/dev/null | grep -c .)"
echo "state done files: $(ls state/*.done | wc -l) failed files: $(ls state/*.failed | wc -l)"
echo PENDING; tr '\n' ' ' < /tmp/st_pend.txt; echo; rm -f /tmp/st_pend.txt /tmp/st_names.txt
ls state/ | grep -i -E 'rchost|rc27' | head
tail -n 4 out/rchost.log 2>/dev/null | cut -c1-200
