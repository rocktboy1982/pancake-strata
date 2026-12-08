#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
. ./env-pos27-102q.sh
$ABTEST_PYTHON tools/pancake/quality_gate.py --help 2>&1 | tail -n 6 | cut -c1-200
