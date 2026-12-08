#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
df -h /home/dan/clone-of-d | tail -1
echo "== top-level sizes (GB)"
du -s --block-size=1M * 2>/dev/null | sort -rn | head -45 | awk '{printf "%7.1f GB  %s\n",$1/1024,$2}'
echo "== results subdirs"
du -s --block-size=1M results/* 2>/dev/null | sort -rn | head -12 | awk '{printf "%7.2f GB  %s\n",$1/1024,$2}'
echo "== state of stages using dirs"
grep -E 'START|END' run.log | tail -3 | cut -c1-60
ls state | grep -E 's960|owbuild'
