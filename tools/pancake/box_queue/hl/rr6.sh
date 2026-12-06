#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
date +%T; df -h /home/dan/clone-of-d | tail -1 | tr -s ' ' | cut -d' ' -f4
grep -E 'START|END|FAIL' run.log | tail -8 | cut -c1-100
ls state/*.failed | wc -l; ls state/*.done | wc -l
echo --- ftval2
ls -t results | grep -i ftval | head -6
grep -h -E 'DRIVER_VALIDATION|VALIDATION' results/ftval2*.txt results/ftv2*.txt 2>/dev/null | head -5 | cut -c1-300
echo --- ink
ls -t results | grep -i -E 'posink|ink-unpark' | head -6
tail -n 6 out/nbposinksmoke.log 2>/dev/null | cut -c1-200
echo --- queue next
awk -F'|' '{print $1}' stages.txt | while read n; do [ -f state/$n.done ] || [ -f state/$n.failed ] || echo $n; done | head -40 | tr '\n' ' '
