#!/bin/sh
# ft_envsample.sh - the ENVIRON PROOF sampler of the flag-tuning screens.  PC-written 2026-12-05, NOT RUN.  Read-only: it only reads /proc.
# Environment (NOT arguments, so that no gate word and no binary path stands on this process's command line):  FT_EXE = the engine binary, FT_OUT = output file, FT_STOP = a file whose existence ends the loop,
# FT_EVERY = seconds between samples (default 5), FT_KEYS = extended regex of the variable names to record (default STRATA_|HSA_|HIP_|GPU_|ROCM_PATH|AMD_).
# Every sample line: "<epoch>|KEY=VALUE" for every matching variable of every process whose /proc/<pid>/exe is FT_EXE.  ft_sum.py asks whether each arm's switch pair was ever seen.
set -u
: "${FT_EXE:?}" "${FT_OUT:?}" "${FT_STOP:?}"
EVERY=${FT_EVERY:-5}; KEYS=${FT_KEYS:-'^(STRATA_|HSA_|HIP_|GPU_|ROCM_PATH|AMD_)'}
: > "$FT_OUT"
while [ ! -e "$FT_STOP" ]; do
  now=$(date +%s)
  for p in /proc/[0-9]*; do
    e=$(readlink "$p/exe" 2>/dev/null) || continue
    [ "$e" = "$FT_EXE" ] || continue
    tr '\0' '\n' < "$p/environ" 2>/dev/null | grep -E "$KEYS" | sed "s/^/$now|/" >> "$FT_OUT"
  done
  sleep "$EVERY"
done
exit 0
