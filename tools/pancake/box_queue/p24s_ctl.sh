#!/bin/sh
# p24s_ctl.sh: control for the batch_rows_parity GPU launch failure: rebuild STOCK upstream v0.2.24 (p24swt, tree guard) with tests ON in build-p24s and run only that test (+ native_grouped_parity/ple_parity as references).
D=/home/dan/clone-of-d/pancake-box/leads-test
TREE=aa8263b97774706a1834fc6a0163b11225d1c881
fail() { echo "ERROR: $*"; exit 1; }
[ -d $D/p24swt ] || fail "no p24swt (run p24smake first)"
GOT=$(git -C $D/p24swt rev-parse HEAD^{tree}); [ "$GOT" = "$TREE" ] || fail "tree mismatch $GOT"
mkdir -p $D/results/p24sctl
echo "build start $(date +%T)"
sh $D/build4.sh $D/p24swt $D/build-p24s ON > $D/results/p24sctl/build.out 2>&1; rc=$?
echo "BUILD_RC=$rc end $(date +%T)"; tail -3 $D/results/p24sctl/build.out
[ $rc -eq 0 ] || fail "build rc=$rc"
export PATH=/opt/rocm/core-10.0/bin:$PATH LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib ROCM_PATH=/opt/rocm/core-10.0 HIP_VISIBLE_DEVICES=0
cd $D/build-p24s || exit 1
for i in 1 2; do /home/linuxbrew/.linuxbrew/bin/ctest -R "^(batch_rows_parity|native_grouped_parity|ple_parity)$" --output-on-failure > $D/results/p24sctl/stock-run$i.log 2>&1; grep -E "tests passed|Test +#" $D/results/p24sctl/stock-run$i.log | cut -c1-120; done
echo "p24s_ctl done"
exit 0
