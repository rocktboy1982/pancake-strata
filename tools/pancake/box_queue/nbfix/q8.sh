#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/pos27wt
grep -n -E 'core-10|LD_LIBRARY_PATH|ROCM' terminal/tools/force_check.py | cut -c1-190 | head -12
echo "## capped tail"; grep -n -E 'LD_LIBRARY|setenv|--setenv|systemd-run|env ' tools/pancake/capped.sh | cut -c1-190 | head -8
