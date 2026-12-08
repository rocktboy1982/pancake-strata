# env-pos27-102.sh + the ABTEST_PYTHON wrapper that makes quality_gate.py use core-10.2
. /home/dan/clone-of-d/pancake-box/leads-test/env-pos27-102.sh
export PY102_REAL="${ABTEST_PYTHON:-python3}"
export ABTEST_PYTHON=/home/dan/clone-of-d/pancake-box/leads-test/hl/py102.sh
