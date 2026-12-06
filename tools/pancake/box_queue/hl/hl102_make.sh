#!/bin/sh
# hl102_make.sh (stage hl102make): the d24 tree (v0.2.24 + dev flags) built against ROCm 10.2 into the NEW dir build-d24-102 (target strata only), via the existing p102_make.sh recipe
# (same CMake options as build-d24, purity and ldd gates).  Skips when build-d24-102/strata already has the policy switches.  NOT RUN (PC session 2026-12-03).  ESTIMATE 20-45 min (p102make is queued with quiet 30).
D=/home/dan/clone-of-d/pancake-box/leads-test
R=$D/results; mkdir -p "$R"
if [ -x $D/build-d24-102/strata ] && [ "$(grep -a -c STRATA_HIPBLASLT_HEURISTIC $D/build-d24-102/strata)" -ge 1 ]; then echo "build-d24-102 already has the switches: skip"; echo "HL102MAKE_DONE rc=0 (skipped)"; exit 0; fi
[ -f $D/build-d24/CMakeCache.txt ] || { echo "ERROR: no $D/build-d24/CMakeCache.txt"; echo "HL102MAKE_DONE rc=2"; exit 2; }
SRC=$D/d24wt B=$D/build-d24-102 REFCACHE=$D/build-d24/CMakeCache.txt TAG=hl102make TARGET=strata ALLOW_HEAD_DIFF=1 sh $D/p24wt/bench/results/2026-12-02-arch/p102_make.sh
rc=$?
[ $rc -eq 0 ] && [ -x $D/build-d24-102/strata ] && [ "$(grep -a -c STRATA_HIPBLASLT_HEURISTIC $D/build-d24-102/strata)" -ge 1 ] || { echo "ERROR: build-d24-102 missing or without the switches (rc=$rc)"; rc=2; }
echo "HL102MAKE_DONE rc=$rc"; exit $rc
