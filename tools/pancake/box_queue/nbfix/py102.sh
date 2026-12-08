#!/bin/sh
# ABTEST_PYTHON wrapper (see py102.py)
case "$1" in *.py) exec "$PY102_REAL" "$(dirname "$0")/py102.py" "$@";; *) exec "$PY102_REAL" "$@";; esac
