#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
grep -n -E 'core-10|LD_LIBRARY|ROCM|ENVF|env-' cheapleads/cl_run.sh | head -14 | cut -c1-200
echo ---
grep -n -E 'core-10|LD_LIBRARY|ROCM_ROOT' rd/nbcl-pass/cheapleads/cl_run.sh 2>/dev/null | head -8 | cut -c1-200
