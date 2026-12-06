#!/bin/sh
# mq_isa.sh [extra clang flags]: gfx1100 device compile of the probe (clang -S, device only) and its VGPR / spill / LDS table (mq_isa_table.py).  PC or box, no GPU.
# CLANG defaults to the box ROCm 10.2 compiler path; on the PC pass CLANG=<sdk clang++> and ROCMPATH=<sdk root> (the PC SDK needs HIP_PATH exported to it).
CLANG=${CLANG:-/opt/rocm/core-10.2/lib/llvm/bin/clang++}
ROCMPATH=${ROCMPATH:-/opt/rocm/core-10.2}
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=${SRC:-$HERE/../../probes/mmq_iu8.hip.cpp}
OUT=${OUT:-${TMPDIR:-/tmp}/mq_probe.s}
"$CLANG" -x hip --offload-arch=gfx1100 --offload-device-only -S -O2 -std=c++17 -w --rocm-path="$ROCMPATH" $EXTRA "$@" "$SRC" -o "$OUT" || exit 1
python3 "$HERE/mq_isa_table.py" "$OUT"
