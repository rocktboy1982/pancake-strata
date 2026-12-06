#!/bin/sh
for r in core-10.0 core-10.2; do echo "== $r"; LD_LIBRARY_PATH=/opt/rocm/$r/lib ldd /mnt/pancake/benchus/build-up/strata 2>&1 | grep -E "not found|hipblas" | head -4; done
ls /opt/rocm/core-10.0/lib | grep -E "libhipblas\.so" | head -3
find /opt/rocm* /home/dan -maxdepth 6 -name 'libhipblas.so.3*' 2>/dev/null | head -3
