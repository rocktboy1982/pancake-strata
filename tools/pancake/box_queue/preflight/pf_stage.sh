#!/bin/sh
# pf_stage.sh [pf_stage.py arguments]    thin wrapper: the PREFLIGHT of queue stages (see pf_stage.py --help).  READ-ONLY, no GPU.  PC-written 2026-12-05, NOT RUN on the box.
#   sh pf_stage.sh --line 'name|quiet|command' [--line ...]       candidate lines
#   sh pf_stage.sh --cands FILE [--position NAME]                  a file of candidate lines
#   sh pf_stage.sh --diff OLD_STAGES NEW_STAGES                    a whole queue-install diff
#   sh pf_stage.sh --queue [--from NAME]                           scan the live stages.txt (marked lines SKIP)
# Exit 0 only when no stage is FAIL.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
command -v python3 >/dev/null 2>&1 || { echo "pf_stage.sh: no python3"; exit 2; }
exec python3 "$HERE/pf_stage.py" "$@"
