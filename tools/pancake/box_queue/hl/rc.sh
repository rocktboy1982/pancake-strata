#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
echo "## /opt/rocm"; ls -la /opt | grep -i rocm | cut -c1-120; ls /opt/rocm 2>/dev/null | head
echo "## sizes"; du -sh /opt/rocm/core-10.0 /opt/rocm/core-10.2 2>/dev/null
echo "## default symlink/ld"; readlink -f /opt/rocm 2>/dev/null; cat /etc/ld.so.conf.d/*rocm* 2>/dev/null | head -5; ls /etc/ld.so.conf.d | head
echo "## packages"; dpkg -l 2>/dev/null | grep -i -E 'rocm|hip|amdgpu|hsa' | awk '{print $2, $3}' | head -30
echo "## builds linking 10.0"
for b in $D/build-*/; do n=$(basename $b); e=$b/strata; [ -x $e ] || continue; if LD_LIBRARY_PATH= ldd $e 2>/dev/null | grep -q 'core-10.0'; then echo "ldd-10.0 $n"; fi; r=$(readelf -d $e 2>/dev/null | grep -i -E 'rpath|runpath' | grep -c 'core-10.0'); [ "$r" != 0 ] && echo "rpath-10.0 $n"; done | head -30
echo "## env files mentioning 10.0"; grep -l 'core-10.0' $D/env-*.sh 2>/dev/null | head -20
echo "## scripts mentioning core-10.0 (count)"; grep -rl 'core-10.0' $D --include=*.sh --include=*.py --include=*.json 2>/dev/null | grep -v -E '/rd/|/results/|\.bak|\.void|/wt/|wt/|/others/|/llama' | head -40 | wc -l
echo "## top dirs"; grep -rl 'core-10.0' $D --include=*.sh --include=*.py 2>/dev/null | grep -v -E '/rd/|/results/|\.bak|\.void|/others/|/llama' | sed "s#$D/##" | cut -d/ -f1-2 | sort | uniq -c | sort -rn | head -15
echo "## procs with 10.0 mapped now"; for p in $(ls /proc | grep -E '^[0-9]+$'); do grep -q 'core-10.0' /proc/$p/maps 2>/dev/null && echo "pid $p $(cat /proc/$p/comm)"; done | head -5
echo "## apt grant"; sudo -n -l 2>/dev/null | grep -i -E 'apt|tee|mkdir' | head -5
