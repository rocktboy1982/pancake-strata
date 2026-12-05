#!/bin/sh
# PC-side preflight of the live queue copy.  usage: sh runpf.sh [extra pf_stage args]
export MSYS_NO_PATHCONV=1
H=$(cd "$(dirname "$0")" && pwd -W 2>/dev/null || pwd)
M=$H/mirror
export PF_RUNLOG=$M/run.log
exec python "$H/../preflight/pf_stage.py" "$@" --d "$M" --logical-root /home/dan/clone-of-d/pancake-box/leads-test --map "/home/dan/clone-of-d=$M/_home" --free-gib 73 --no-lint
