#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
O=$D/hl/probe_ink_a.out
{
echo "== tools"; for t in git python3 sha256sum md5sum rsync timeout pgrep ldd awk sed readlink nice hipcc rocm-smi cmp df du find mktemp mv ln; do printf '%s: ' $t; command -v $t || echo MISSING; done
git --version; python3 --version; rsync --version | head -1; /home/linuxbrew/.linuxbrew/bin/cmake --version | head -1; ls -l /bin/sh
PYV=/home/dan/clone-of-d/src/Strata-win/.venv/bin/python; ls -l $PYV; $PYV --version
echo "== rocm"; ls -l /opt/rocm/core-10.0/lib/llvm/bin/clang++ /opt/rocm/core-10.0/bin/hipcc /opt/rocm/core-10.0/lib/cmake/hip /opt/rocm/core-10.0/lib/cmake/hipblaslt 2>&1 | head
echo "== dirs"; ls -ld $D/inkwt $D/bin $D/inkling/all $D/build-ink $D/p24wt $D/tmp $D/state-q20 2>&1; ls -la $D/bin | head -20
echo "== ink_bin.sha256"; cat $D/results/ink/ink_bin.sha256; ls -la $D/results/ink | head -80
echo "== data"; ls -la /home/dan/clone-of-d/Strata-data/inkling2-mini/
echo "== df"; df -h / /home/dan/clone-of-d /mnt/hdd1 2>&1; df -B1 --output=avail $D | tail -1
echo "== sizes"; for d in build-p24 build-q20 build-ink build-d24 q20build q20 q20r2 results/ink; do du -sh $D/$d 2>&1 | head -1; done
echo "== state"; ls -la $D/state-q20 $D/q20 $D/q20build 2>&1 | head -60
echo "== cache copies"; cp $D/build-p24/CMakeCache.txt $D/hl/cache_p24.txt
echo "== procs"; ps -eo pid,etimes,args | grep -v grep | grep -E "leads-run|sh .*leads-test" | cut -c1-200 | head
} > $O 2>&1
