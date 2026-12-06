#!/bin/sh
# cl_envcheck.sh - read-only: prints the GPU_MAX_HW_QUEUES / HSA_* / HIP_* variables of the running ENGINE process(es), from /proc/<pid>/environ.  Use it ONCE while a cl-hsa-* stage is on
# an arm start (the engine of that arm is up for ~2 min): the arm's variable must show here, the ref arms must not carry it.  Needs the same user as the engine.  Changes nothing.
for p in /proc/[0-9]*; do
  c=$(cat "$p/comm" 2>/dev/null) || continue
  case "$c" in
    st[r]ata*) echo "pid ${p#/proc/} comm $c"; tr '\0' '\n' < "$p/environ" 2>/dev/null | grep -E '^(GPU_MAX_HW_QUEUES|HSA_|HIP_VISIBLE|STRATA_ADAPT_MID)' | sed 's/^/   /' ;;
  esac
done
echo "cl_envcheck done"
