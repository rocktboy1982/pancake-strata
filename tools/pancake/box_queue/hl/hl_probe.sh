#!/bin/sh
# hl_probe.sh (stage hlprobe): READ-ONLY preflight of the hipBLASLt program T1 (PLAN-hipblaslt-program.md), no GPU, no model.  NOT RUN (PC session 2026-12-03).
# Needs: nothing.  Writes $D/results/hlprobe.txt; last line HLPROBE_DONE rc=N.  rc 0 = T1 can run; rc 2 = a required piece is missing (the first ERROR line says which).
D=/home/dan/clone-of-d/pancake-box/leads-test
R=$D/results; OUT=$R/hlprobe.txt; mkdir -p "$R" "$D/hl" "$D/tmp"
fail=0
say() { echo "$*" | tee -a "$OUT"; }
: > "$OUT"
say "hlprobe $(date '+%F %T')"
need() { [ -e "$1" ] || { say "ERROR: missing $1 ($2)"; fail=2; }; }
need $D/build-d24/strata "10.0 binary with the dev switches (diet24 build)"
need $D/d24wt/engine/src/prefill/gemm.cu "the tree build-d24 was made from"
need $D/tune102p/gfx1100-hipblaslt-100500.txt "73-row 10.2 table (stage tune102p)"
need $D/env-p24.sh "stage environment"
need $D/mrgwt/bench/results/2026-12-02-arch/screenp.sh "screenp"
need $D/p24wt/bench/results/2026-12-02-arch/p102_make.sh "10.2 build recipe"
need /opt/rocm/core-10.2/lib "ROCm 10.2"
need /opt/rocm/core-10.0/lib "ROCm 10.0"
# 1. the policy switches must be in the SOURCE and in the BINARY (positives / p24wt / build-p24 do not have them)
for s in STRATA_HIPBLASLT_HEURISTIC STRATA_HIPBLASLT_WARN_MISSING STRATA_HIPBLASLT_TABLE_STRICT STRATA_HIPBLASLT_WARMUP; do
  n_src=$(grep -c "$s" $D/d24wt/engine/src/prefill/gemm.cu 2>/dev/null); n_bin=$(grep -a -c "$s" $D/build-d24/strata 2>/dev/null)
  say "switch $s: d24wt gemm.cu matches=$n_src, build-d24 binary matches=$n_bin"
  [ "${n_bin:-0}" -ge 1 ] || { say "ERROR: build-d24 lacks $s: T1 needs a dev-switch build (coding brief hipb-policy-build in the plan: positives + dev's T-1770/T-1918 block), stage hlmake"; fail=2; }
done
n_p=$(grep -a -c STRATA_HIPBLASLT_HEURISTIC $D/build-p24/strata 2>/dev/null); say "info: build-p24 (port) HEURISTIC matches=$n_p (expected 0)"
if [ -x $D/build-d24-102/strata ]; then
  n=$(grep -a -c STRATA_HIPBLASLT_HEURISTIC $D/build-d24-102/strata); say "build-d24-102 exists, HEURISTIC matches=$n"
else say "info: build-d24-102 does not exist yet (stage hl102make builds it)"; fi
# 2. what the two libraries know (answers plan unknowns U1, U2)
for v in 10.0 10.2; do
  L=$(ls /opt/rocm/core-$v/lib/libhipblaslt.so.1.* 2>/dev/null | head -1); say "core-$v libhipblaslt: ${L:-none}"
  [ -n "$L" ] && say "core-$v env names in libhipblaslt: $(grep -a -o 'HIPBLASLT_TUNING_[A-Z_]*\|TENSILE_SOLUTION_SELECTION_METHOD\|HIPBLASLT_LOG_MASK' $L | sort -u | tr '\n' ' ')"
  say "core-$v hipblaslt tools in bin: $(ls /opt/rocm/core-$v/bin 2>/dev/null | grep -i 'hipblaslt' | tr '\n' ' ')"
  say "core-$v rocblas-bench: $(ls /opt/rocm/core-$v/bin 2>/dev/null | grep -i 'rocblas-bench' | tr '\n' ' ')"
done
# 3. the absent-table path of the spec must really be absent
[ -e $D/p24wt/terminal/tools/hip/absent-gfx1100-hipblaslt-table.txt ] && { say "ERROR: the 'absent' table file exists: the fallback arms would load it"; fail=2; }
# 4. disk and box state
say "disk: $(df -h /home/dan/clone-of-d | tail -1)"
FREE_GB=$(df -BG /home/dan/clone-of-d | tail -1 | awk '{gsub("G","",$4); print $4}')
[ "${FREE_GB:-0}" -ge 30 ] || { say "ERROR: free disk ${FREE_GB} GB < 30 (floor 25)"; fail=2; }
say "gpu: $(rocm-smi --showuse 2>/dev/null | grep -i 'GPU use' | head -2 | tr '\n' ' ')"
say "tune102p header: $(grep -m1 STRATA_HIPBLASLT_TUNING $D/tune102p/gfx1100-hipblaslt-100500.txt) rows=$(grep -vc '^#\|^STRATA_' $D/tune102p/gfx1100-hipblaslt-100500.txt)"
echo "$fail" > "$R/hlprobe.rc"; say "HLPROBE_DONE rc=$fail"; exit $fail
