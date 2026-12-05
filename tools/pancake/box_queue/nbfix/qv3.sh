#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
grep -n -E 'core-10|LD_LIBRARY|ROCM|HIPBLASLT_TUNING|env-' wbg/wbg_qg.sh wbg/wbg_common.sh | cut -c1-210 | head -20
echo "--- rd copy"; grep -n -E 'core-10|LD_LIBRARY|env-' rd/gp-q20-qg/wbg/wbg_qg.sh rd/gp-q20-qg/wbg/wbg_common.sh 2>/dev/null | cut -c1-210 | head
echo "--- helper scripts qg calls"; grep -n -E 'python|\.py|\.sh' wbg/wbg_qg.sh | head -14 | cut -c1-200
