#!/bin/sh
# p102_xs.sh (stage p102xs, optional): does the default-off STRATA_GRWN_SCALAR_XS fix (grwn_scalar_xs.patch, LEADS.md AC47) make hip_prefill_gr_write_norm_parity pass on ROCm 10.2?  Box job, NOT RUN (PC session 2026-12-02, branch dev-r102).
# Uses a SEPARATE detached worktree $D/p24xswt (the commit of p24wt, plus grwn_scalar_xs.patch); p24wt, build-p24 and build-p24-102 are not touched.
#   1. git -C p24wt worktree add --detach $D/p24xswt HEAD        (skipped when it exists; it is reset to p24wt's HEAD first and the patches are applied again)
#   2. p102_make.sh with SRC=$D/p24xswt B=$D/build-p24-102-xs TAG=p102xs TARGET=hip_prefill_gr_write_norm_parity HIPDEFS=-DSTRATA_GRWN_SCALAR_XS=1   (core-10.2, both gates)
#   3. runs the parity binary: default build (build-p24-102, the macro OFF, the EXTENDED test copied into p24xswt is NOT in that binary: the T-2000 cases) is the control of p102tests; here the macro-ON binary runs the extended cases on 10.2,
#      and the macro-OFF extended binary (second build dir build-p24-102-xs0, TARGET only) runs the same extended cases: the pair says (a) does the fix remove the 10.2 mismatch, (b) are the new odd / half-aligned strides also wrong without it.
# Ends with P102XS_DONE.  Duration (g): two target builds 3-5 min each (strata_prefill and its libraries; the hip_prefill_gr_write_norm_parity target only) + 1 min of runs = about 10 min.
D=/home/dan/clone-of-d/pancake-box/leads-test
P=$D/p24wt; X=$D/p24xswt; K=bench/results/2026-12-02-arch
fail() { echo "ERROR p102xs: $*"; echo P102XS_DONE; exit 2; }
[ -f $P/$K/grwn_scalar_xs.patch ] || fail "no $P/$K/grwn_scalar_xs.patch (sync the kit first)"
[ -f $P/engine/tests/hip/prefill_gr_write_norm_parity.cpp ] || fail "no test source in p24wt"
if [ ! -d $X ]; then git -C $P worktree add --detach $X HEAD > $D/results/p102xs-wt.log 2>&1 || fail "worktree add failed (see results/p102xs-wt.log)"; fi
git -C $X reset --hard $(git -C $P rev-parse HEAD) > /dev/null 2>&1 || fail "reset of $X failed"
git -C $X apply $P/$K/grwn_scalar_xs.patch || fail "grwn_scalar_xs.patch does not apply to $(git -C $P rev-parse --short HEAD) (the port's kernels.cu changed? the patch is for the scalar-fallback block of gr_write_norm_rs_kernel)"
# the extended parity test (more odd strides): the synced p24wt copy is the dev-r102 one only if the sync carried it; copy it over the worktree's
cp $P/engine/tests/hip/prefill_gr_write_norm_parity.cpp $X/engine/tests/hip/prefill_gr_write_norm_parity.cpp
grep -q "D + 3" $X/engine/tests/hip/prefill_gr_write_norm_parity.cpp || echo "WARN: the test in p24wt is the OLD one (no D + 3 case): sync engine/tests/hip/prefill_gr_write_norm_parity.cpp from dev-r102 into p24wt first, else this run only repeats the T-2000 cases"
R=/opt/rocm/core-10.2
for V in 1 0; do
  if [ $V = 1 ]; then BD=$D/build-p24-102-xs; TG=p102xs; DEFS="-DSTRATA_GRWN_SCALAR_XS=1"; else BD=$D/build-p24-102-xs0; TG=p102xs0; DEFS=""; fi
  SRC=$X B=$BD TAG=$TG TARGET=hip_prefill_gr_write_norm_parity HIPDEFS="$DEFS" ALLOW_HEAD_DIFF=1 sh $P/$K/p102_make.sh > $D/results/$TG.stdout 2>&1
  echo "$TG: $(tail -1 $D/results/$TG.stdout)"
  exe=$(find $BD -maxdepth 3 -name hip_prefill_gr_write_norm_parity -type f 2>/dev/null | head -1)
  [ -x "$exe" ] || { echo "$TG: no binary"; continue; }
  ( export LD_LIBRARY_PATH=$R/lib ROCM_PATH=$R HIP_VISIBLE_DEVICES=0; "$exe" > $D/results/$TG-parity.txt 2>&1; echo "$TG parity (macro '${DEFS:-off}', ROCm 10.2) rc=$?: $(grep -c identical $D/results/$TG-parity.txt) identical, $(grep -c DIFFERS $D/results/$TG-parity.txt) DIFFERS; $(tail -1 $D/results/$TG-parity.txt)" )
  grep -E "MISMATCH|DIFFERS" $D/results/$TG-parity.txt | head -12
done
echo P102XS_DONE
exit 0
