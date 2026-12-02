#!/bin/sh
# stock_tests.sh - cheap smoke of the stock build (no ctest: tests are OFF in build-stock). Prints ERROR: ... and exits 1 on a failed check.
D=/home/dan/clone-of-d/pancake-box/leads-test
B=$D/build-stock/strata
export PATH=/opt/rocm/core-10.0/bin:$PATH LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib ROCM_PATH=/opt/rocm/core-10.0 HIP_VISIBLE_DEVICES=0
fail() { echo "ERROR: $*"; exit 1; }
[ -x "$B" ] || fail "$B missing (run stage stockmake first)"
echo "head: $(cat $D/build-stock/HEAD 2>/dev/null)"
sha256sum -c "$D/build-stock/SHA256" || fail "binary changed since the build"
if ldd "$B" 2>&1 | grep -q "not found"; then ldd "$B" | grep "not found"; fail "unresolved libraries"; fi
V=$(timeout 60 "$B" --version 2>&1) || fail "--version failed: $V"
echo "version: $V"
case "$V" in *0.2.23*) ;; *) echo "WARN: version line does not say 0.2.23: $V" ;; esac
timeout 60 "$B" --help > /dev/null 2>&1 || fail "--help failed"
echo "stock_tests: OK"
