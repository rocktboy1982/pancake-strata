#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
for t in hip_prefill_gr_write_norm_parity kv_window_parity native_grouped_parity batch_rows_parity; do
  for b in up27-102 pos27-102 rc27-102 up27 pos27; do
    f=$(find $D/build-$b -name $t -type f -perm -u+x 2>/dev/null | head -1)
    [ -n "$f" ] && echo "$t $b $(sha256sum $f | cut -c1-16) $(stat -c %y $f | cut -c1-16)"
  done
done
for b in up27-102 pos27-102 rc27-102; do
  for l in $(find $D/build-$b -name 'libstrata_prefill*' -o -name 'libstrata_kernels*' -o -name 'libstrata_hip_runtime*' 2>/dev/null | head -6); do echo "LIB $b $(basename $l) $(sha256sum $l | cut -c1-16)"; done
done
echo; grep -a -n -c . $D/results/nb/nbtest-up27.txt
for n in 1 2 3; do :; done
echo CT; uptime; ps -eo pid,etime,args | grep -E 'ctest|parity' | grep -v grep | head
