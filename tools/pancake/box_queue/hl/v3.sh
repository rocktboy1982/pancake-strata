#!/bin/sh
d=$(ls -dt /home/dan/auto-runs/kn27rb-* | head -1)
echo "-- time.out"; tail -n 14 $d/time.out | cut -c1-200
echo "-- probes"; ls $d/probes | head -20
for f in $d/probes/*; do case "$f" in *rate*|*iu4*|*int4*) echo "== $f"; tail -n 8 "$f" | cut -c1-200;; esac; done | head -60
