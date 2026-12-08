#!/bin/sh
# par24.sh (stage par24): GPU bit-exactness checks of the new default-off GPU switches on the d24all2 build:
# native_expert_parity --synthetic for the NT loads (STRATA_GPU_NT_LOADS) and the mode-8 variants (global weights, DPP, 12 waves).
D=/home/dan/clone-of-d/pancake-box/leads-test
RES=$D/results
P=$(find $D/build-d24 -name native_expert_parity -type f | head -1)
[ -n "$P" ] || { echo "ERROR no native_expert_parity binary"; echo "PAR24_DONE rc=2"; exit 2; }
bad=0
for pair in iq3_s/iq4_nl iq3_s/q5_0; do
  n=$(echo $pair | tr '/' '_')
  for nt in 0 1; do
    STRATA_GPU_NT_LOADS=$nt "$P" --synthetic $pair > $RES/par24-nt-$n-nt$nt.txt 2>&1 && echo "NT $pair NT=$nt: ok" || { echo "NT $pair NT=$nt: FAILED"; tail -5 $RES/par24-nt-$n-nt$nt.txt; bad=1; }
    grep -q "bitwise equal" $RES/par24-nt-$n-nt$nt.txt || { echo "NT $pair NT=$nt: no 'bitwise equal' line"; bad=1; }
  done
done
for pair in iq2_s/q2_0 iq2_xxs/q2_0 iq1_m/q2_0 iq3_s/iq4_nl iq3_xxs/iq4_nl iq4_xs/iq4_nl; do
  n=$(echo $pair | tr '/' '_')
  for on in 0 1; do
    if [ $on -eq 1 ]; then export STRATA_GPU_GLOBAL_WEIGHTS=1 STRATA_GPU_DPP_SHFL=1 STRATA_GPU_MOE_WAVES=12; else unset STRATA_GPU_GLOBAL_WEIGHTS STRATA_GPU_DPP_SHFL STRATA_GPU_MOE_WAVES; fi
    "$P" --synthetic $pair > $RES/par24-var-$n-env$on.txt 2>&1 && echo "VAR $pair env=$on: ok" || { echo "VAR $pair env=$on: FAILED"; tail -5 $RES/par24-var-$n-env$on.txt; bad=1; }
    grep "gpu mode-8 variants" $RES/par24-var-$n-env$on.txt | head -1
    grep -q "bitwise equal" $RES/par24-var-$n-env$on.txt || { echo "VAR $pair env=$on: no 'bitwise equal' line"; bad=1; }
  done
done
unset STRATA_GPU_GLOBAL_WEIGHTS STRATA_GPU_DPP_SHFL STRATA_GPU_MOE_WAVES
echo "$bad" > $RES/par24.rc
echo "PAR24_DONE rc=$bad"
exit 0
