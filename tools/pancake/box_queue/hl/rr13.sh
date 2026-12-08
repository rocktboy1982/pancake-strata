#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
grep -E 'START|END|FAIL' run.log | awk '$1=="2026-12-06" && $2>="14:08:00"' | cut -c1-200
echo ---- failed new
ls -t state/*.failed | head -4
for n in pf27cmpq pf27cmpo; do echo "== out/$n.log"; tail -n 12 out/$n.log | cut -c1-260; done
echo "== ftval3"; grep -h -E 'DRIVER_VALIDATION2|verdict' results/ftval3.dv.txt 2>/dev/null | head -5 | cut -c1-300
