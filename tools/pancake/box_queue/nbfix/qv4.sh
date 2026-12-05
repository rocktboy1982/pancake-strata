#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
for w in pos27wt dev27wt; do echo "## $w"; grep -n -E 'core-10|/opt/rocm|LD_LIBRARY_PATH|ROCM_PATH' $w/tools/pancake/quality_gate.py | cut -c1-200 | head -8; done
echo "## env-pos27-102"; grep -n -E 'rocm|LD_LIB|ROCM|HIP' env-pos27-102.sh | cut -c1-200 | head -8
echo "## qg engine log (first lines)"; ls results/gp-q20-qg/ | head -5
grep -l -E 'core-10' results/gp-q20-qg/*.log 2>/dev/null | head -3
