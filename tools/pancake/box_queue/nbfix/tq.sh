#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
. ./env-pos27-102q.sh
pwd
$ABTEST_PYTHON tools/pancake/quality_gate.py --help 2>&1 | head -n 4 | cut -c1-150
