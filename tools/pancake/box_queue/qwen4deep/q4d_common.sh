# q4d_common.sh - sourced by q4d_run.sh q4d_make.sh q4d_tune.sh q4d_fixpreset.sh.  POSIX sh, safe under `sh -u`.  PC-written 2026-12-05, NOT RUN on the box.
# Builds on the q4 package (q4_common.sh: say / finish / free_gib / need_nvme / need_hdd / busy, TREE, BDIR, EXE, ROCM, PY).  Results of this package: $R/q4d/ (logs, summaries, verdicts, safe.env), $R/q4dNAME.rc.
# Overrides (stub tests ONLY): Q4D_D Q4D_Q Q4_D Q4_Q Q4_R Q4_HDDROOT Q4_NVME Q4_NVME_FLOOR_GIB Q4_HDD_KEEP_GIB Q4_PY Q4D_EXE Q4D_HARNESS.
Q4D_BASE=${Q4D_D:-${Q4_D:-/home/dan/clone-of-d/pancake-box/leads-test}}
Q4D=${Q4D_Q:-$Q4D_BASE/q4d}                 # this package
. "${Q4_Q:-$Q4D_BASE/q4}/q4_common.sh"      # defines D Q R QR(=results/q4) HDDROOT NVME PY ROCM TREE BDIR EXE say finish need_nvme need_hdd busy
ROCM=${Q4D_ROCM:-$ROCM}                    # (stub tests only)
QR=$R/q4d                                   # logs / summaries of THIS package (say() and finish() read $QR at call time)
mkdir -p "$QR" 2>/dev/null
Q4D_NOFP8_EXE=$D/build-q4l-nofp8-102/strata
Q4D_OPT_BDIR=$D/build-q4l-opt-102
Q4D_TABLE=$QR/gfx1100-hipblaslt-100500-q4.txt
# need_rc NAME : results/NAME.rc must be 0
need_rc() { [ "$(cat "$R/$1.rc" 2>/dev/null)" = 0 ] || { say "ERROR results/$1.rc is not 0 (stage $1)"; finish 2; }; }
