#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
tot=0; done_=0; fail=0; pend=0
while IFS='|' read -r nm qm cmd; do
  case "$nm" in ''|'#'*) continue;; esac
  tot=$((tot+1))
  if [ -e state/$nm.done ]; then done_=$((done_+1)); elif [ -e state/$nm.failed ]; then fail=$((fail+1)); else pend=$((pend+1)); echo "$nm" >> /tmp/pend_list.$$; fi
done < stages.txt
echo "lines=$tot done=$done_ failed=$fail pending=$pend"
echo "--- pending, file order"; tr '\n' ' ' < /tmp/pend_list.$$ | fold -w 200; echo; rm -f /tmp/pend_list.$$
date +%T; grep -E 'START|END|FAIL' run.log | tail -2 | cut -c1-100
