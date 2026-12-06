#!/bin/sh
d=$(ls -dt /home/dan/auto-runs/kn27rb-* 2>/dev/null | head -1); echo $d; ls $d | head -20
for f in $d/B*.txt $d/B*.log $d/time*.txt; do [ -f $f ] && { echo "-- $f"; tail -n 14 $f | cut -c1-200; }; done
echo "-- verdict"; cat $d/verdict.txt 2>/dev/null | cut -c1-200
for f in $d/C_wmma_rate*.txt $d/C*rate*; do [ -f $f ] && { echo "-- $f"; tail -n 12 $f | cut -c1-200; }; done
for f in $d/C_int4_wmma*parity* $d/C_int4_wmma.txt $d/C_int4_moe*; do [ -f $f ] && { echo "-- $f"; tail -n 6 $f | cut -c1-200; }; done
