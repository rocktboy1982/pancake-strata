#!/bin/sh
# tests/test_pf.sh - runs every stub test of the preflight package under `sh -u` (PC; no box, no GPU).  Usage: cd preflight && sh -u tests/test_pf.sh
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd)
cd "$HERE" || exit 2
PY=${PY:-python3}; command -v "$PY" >/dev/null 2>&1 || PY=python
rc=0
for f in pf_preread.sh pf_noise.sh pf_stage.sh lean/nb_trio.sh lean/q4_base.sh lean/ft_run.sh tests/test_pf.sh; do
  sh -n "$f" && echo "sh -n ok   $f" || { echo "sh -n FAIL $f"; rc=1; }
  if grep -q "$(printf '\r')" "$f"; then echo "CR in $f"; rc=1; fi
done
for f in pf_*.py qinstall.py lean/*.py tests/*.py; do
  "$PY" -c "import ast,sys; ast.parse(open(sys.argv[1], encoding='utf-8').read())" "$f" && echo "py ok      $f" || { echo "py FAIL    $f"; rc=1; }
done
"$PY" -W ignore -m unittest tests.test_lean || rc=1
"$PY" -W ignore -m unittest tests.test_pf_stage || rc=1
"$PY" -W ignore -m unittest tests.test_lint_hook || rc=1
"$PY" -W ignore -m unittest tests.test_trio_verdict || rc=1
"$PY" -c "
import glob, sys
bad = [f for pat in ('*.py', '*.sh', 'lean/*', 'tests/*') for f in glob.glob(pat) if f.endswith(('.py', '.sh')) and b'\r' in open(f, 'rb').read()]
print('CR audit (bytes, all .py/.sh):', 'FAIL ' + ' '.join(bad) if bad else 'ok')
sys.exit(1 if bad else 0)" || rc=1
echo "test_pf.sh rc=$rc"
exit $rc
