#!/bin/sh
# ink_mall_probe.sh (stage inkr2mall): build and run ink_mall_probe.hip.cpp (Infinity Cache read-twice bandwidth + weight-prefetch chain test).  Box job, NOT RUN.  Needs hipcc (ROCm 10.x or 7.x) and an idle GPU.
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/chain2/ink_chain_common.sh
OUT=$RES/inkr2-mall.txt; finish() { echo "INKR2MALL_DONE rc=$1"; echo "$1" > "$RES/inkr2mall.rc"; exit "$1"; }
HIPCC=$(command -v hipcc || ls /opt/rocm*/bin/hipcc 2>/dev/null | tail -1); [ -n "$HIPCC" ] || { say "no hipcc"; finish 2; }
[ -s "$OUT" ] && cp -p "$OUT" "$OUT.prev"   # the 22:10 run of stage inkmallall wrote this file: keep it
mkdir -p "$RES/inkr2-mall"; "$HIPCC" -O3 --offload-arch=gfx1100 -o "$RES/inkr2-mall/probe" "$IKC/ink_mall_probe.hip.cpp" > "$RES/inkr2-mall/build.log" 2>&1 || { tail -5 "$RES/inkr2-mall/build.log"; finish 3; }
{ date; timeout -k 20 900 "$RES/inkr2-mall/probe" 39 48 20; echo "probe rc=$?"; } > "$OUT" 2>&1
cat "$OUT"; finish 0
