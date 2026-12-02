# sourced by a stage that works INSIDE the stock tree (env-pos.sh semantics: D, cd into the worktree, ROCm 10.0, the python of the harness, same TMPDIR / results).
# NOT for the comparison itself: tools/pancake/abtest.py and the specs live in the positives / dev checkout, so stage cmp1 sources env-pos.sh
# (the arms name their binaries by absolute path: stock = $D/build-stock/strata, pancake = $D/build-pos/strata; stock_tests.sh needs no env file).
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/stockwt || exit 1
export PATH=/opt/rocm/core-10.0/bin:$PATH LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib ROCM_PATH=/opt/rocm/core-10.0 HIP_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
export ABTEST_PYTHON=/home/dan/clone-of-d/src/Strata-win/.venv/bin/python ABTEST_PREREAD=2 ABTEST_SETTLE_AFTER_LONG_S=20
export TMPDIR=$D/tmp
mkdir -p $D/results
